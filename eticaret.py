"""E-ticaret sipariş iade riski: veri hazırlama ve puan kartı (scorecard) modülü.

Analiz birimi: SİPARİŞ (fatura). Etiket: siparişten sonraki IADE_PENCERESI gün
içinde, siparişin en az bir kalemi iptal/iade edildiyse iade = 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

IADE_PENCERESI = 30          # gün: etiket gözlem penceresi
ISINMA_GUN = 90              # ilk günler yalnızca müşteri/ürün geçmişi biriktirir
URUN_KODU_DESENI = r"^\d{5}[A-Za-z]*$"   # POST, DOT, M, BANK CHARGES vb. dışlanır
YUVARLAMA_K = 20             # ürün iade oranı için Bayesçi yumuşatma katsayısı

OZELLIKLER = [
    "tutar", "toplam_adet", "kalem_sayisi", "ort_birim_fiyat", "max_birim_fiyat",
    "max_kalem_adedi", "saat", "haftanin_gunu", "ay", "yurtdisi",
    "onceki_siparis", "onceki_iade_orani", "son_siparisten_gun", "urun_gecmis_iade",
]


# ---------------------------------------------------------------- veri okuma
def veri_oku(yol: str) -> pd.DataFrame:
    """Online Retail (I veya II), xlsx/csv. Sütun adlarını ortak şemaya çevirir."""
    if str(yol).lower().endswith((".csv", ".csv.gz")):
        try:
            df = pd.read_csv(yol, encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:      # Kaggle csv'leri Latin-1 olabiliyor
            df = pd.read_csv(yol, encoding="ISO-8859-1", low_memory=False)
    else:
        df = pd.concat(pd.read_excel(yol, sheet_name=None).values(), ignore_index=True)
    df = df.rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice",
                            "Customer ID": "CustomerID"})
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


# ------------------------------------------------------------------ temizleme
def temizle(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(satışlar, iptaller, adım adım temizlik raporu) döndürür."""
    rapor = []

    def kaydet(ad, d):
        iptal = d["InvoiceNo"].str.startswith("C")
        fatura = d.drop_duplicates("InvoiceNo")["InvoiceNo"]
        rapor.append({"adim": ad, "satir": len(d), "fatura": len(fatura),
                      "iptal_satir_%": 100 * iptal.mean(),
                      "iptal_fatura_%": 100 * fatura.str.startswith("C").mean()})

    d = df.copy(); kaydet("Ham veri", d)
    d = d.drop_duplicates(); kaydet("Tam tekrar eden satırlar silindi", d)
    d = d[d["CustomerID"].notna()]; kaydet("CustomerID eksik satırlar silindi", d)
    d = d[d["StockCode"].str.match(URUN_KODU_DESENI)]; kaydet("Ürün dışı kodlar silindi", d)
    d = d[d["UnitPrice"] > 0]; kaydet("Fiyatı <= 0 satırlar silindi", d)
    iptal = d["InvoiceNo"].str.startswith("C")
    satis = d[~iptal & (d["Quantity"] > 0)].copy()
    iade = d[iptal & (d["Quantity"] < 0)].copy()
    kaydet("Tutarsız işaretli satırlar silindi", pd.concat([satis, iade]))
    return satis, iade, pd.DataFrame(rapor)


def iade_eslestir(satis: pd.DataFrame, iade: pd.DataFrame):
    """İptal satırlarını aynı müşteri+ürünün ÖNCEKİ satışlarına LIFO ile eşler.

    Döndürür: (iade_tarihi sütunlu satışlar, eşleşme kayıtları).
    """
    satis = satis.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
    anahtar = ["CustomerID", "StockCode"]
    olaylar = pd.concat([
        satis[anahtar + ["InvoiceDate", "Quantity"]].assign(tur=0, sira=satis.index),
        iade[anahtar + ["InvoiceDate", "Quantity"]].assign(tur=1, sira=-1),
    ]).sort_values(anahtar + ["InvoiceDate", "tur"], kind="stable")

    iade_tarihi = np.full(len(satis), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    kayitlar, yigin, onceki = [], [], None
    for musteri, urun, tarih, adet, tur, sira in olaylar.itertuples(index=False):
        if (musteri, urun) != onceki:
            yigin, onceki = [], (musteri, urun)
        if tur == 0:
            yigin.append([sira, adet, tarih])
            continue
        istenen = kalan = -adet
        while kalan > 0 and yigin:
            son = yigin[-1]
            alinan = min(kalan, son[1])
            if np.isnat(iade_tarihi[son[0]]):
                iade_tarihi[son[0]] = np.datetime64(tarih)
                kayitlar.append((son[0], (tarih - son[2]).total_seconds() / 86400))
            kalan -= alinan
            son[1] -= alinan
            if son[1] == 0:
                yigin.pop()
        kayitlar.append((-1, istenen - kalan))   # eşleşen adet (özet için)
    satis["iade_tarihi"] = iade_tarihi
    k = pd.DataFrame(kayitlar, columns=["sira", "deger"])
    ozet = {"iptal_satiri": len(iade),
            "eslesen_adet_%": 100 * k.loc[k.sira == -1, "deger"].sum() / -iade["Quantity"].sum(),
            "gecikme_gun": k.loc[k.sira >= 0, "deger"].to_numpy()}
    return satis, ozet


# -------------------------------------------------------- özellik mühendisliği
def _onceki_toplam(anahtar_olay, zaman_olay, anahtar_sorgu, zaman_sorgu):
    """Her sorgu için aynı anahtarda, zamanı KESİN olarak daha erken olay sayısı."""
    olay = {k: np.sort(v.to_numpy()) for k, v in zaman_olay.groupby(anahtar_olay)}
    sonuc = np.zeros(len(zaman_sorgu))
    sorgu = zaman_sorgu.to_numpy()
    for k, idx in pd.Series(anahtar_sorgu.to_numpy()).groupby(anahtar_sorgu.to_numpy()).indices.items():
        if k in olay:
            sonuc[idx] = np.searchsorted(olay[k], sorgu[idx], side="left")
    return sonuc


def siparis_tablosu(satis: pd.DataFrame, pencere: int = IADE_PENCERESI,
                    isinma: int = ISINMA_GUN) -> pd.DataFrame:
    """Sipariş seviyesinde, yalnızca sipariş ANINDA bilinen özellikleri üretir."""
    s = satis.copy()
    s["satir_tutar"] = s["Quantity"] * s["UnitPrice"]

    # Ürünün o ana kadarki iade oranı (geleceğe bakmadan)
    var = s["iade_tarihi"].notna()
    n = _onceki_toplam(s["StockCode"], s["InvoiceDate"], s["StockCode"], s["InvoiceDate"])
    r = _onceki_toplam(s.loc[var, "StockCode"], s.loc[var, "iade_tarihi"],
                       s["StockCode"], s["InvoiceDate"])
    tum_n = np.searchsorted(np.sort(s["InvoiceDate"].to_numpy()), s["InvoiceDate"].to_numpy())
    tum_r = np.searchsorted(np.sort(s.loc[var, "iade_tarihi"].to_numpy()),
                            s["InvoiceDate"].to_numpy())
    genel = tum_r / np.maximum(tum_n, 1)
    s["urun_gecmis_iade"] = (r + YUVARLAMA_K * genel) / (n + YUVARLAMA_K)

    o = s.groupby("InvoiceNo").agg(
        tarih=("InvoiceDate", "min"), CustomerID=("CustomerID", "first"),
        ulke=("Country", "first"), tutar=("satir_tutar", "sum"),
        toplam_adet=("Quantity", "sum"), kalem_sayisi=("StockCode", "nunique"),
        max_birim_fiyat=("UnitPrice", "max"), max_kalem_adedi=("Quantity", "max"),
        urun_gecmis_iade=("urun_gecmis_iade", "mean"), iade_tarihi=("iade_tarihi", "min"),
    ).reset_index().sort_values(["tarih", "InvoiceNo"]).reset_index(drop=True)

    o["ort_birim_fiyat"] = o["tutar"] / o["toplam_adet"]
    o["saat"] = o["tarih"].dt.hour
    o["haftanin_gunu"] = o["tarih"].dt.dayofweek
    o["ay"] = o["tarih"].dt.month
    o["yurtdisi"] = (o["ulke"] != "United Kingdom").astype(int)

    # Müşteri geçmişi: yalnızca bu siparişten ÖNCE gerçekleşmiş bilgiler
    o["onceki_siparis"] = _onceki_toplam(o["CustomerID"], o["tarih"], o["CustomerID"], o["tarih"])
    v = o["iade_tarihi"].notna()
    onceki_iade = _onceki_toplam(o.loc[v, "CustomerID"], o.loc[v, "iade_tarihi"],
                                 o["CustomerID"], o["tarih"])
    o["onceki_iade_orani"] = np.where(
        o["onceki_siparis"] > 0, onceki_iade / o["onceki_siparis"].clip(lower=1), -1)
    fark = o.groupby("CustomerID")["tarih"].diff().dt.total_seconds() / 86400
    o["son_siparisten_gun"] = fark.fillna(-1)          # -1 = ilk sipariş

    gecikme = (o["iade_tarihi"] - o["tarih"]).dt.total_seconds() / 86400
    o["iade"] = (gecikme <= pencere).astype(int)

    # Sağdan sansür: penceresi dolmamış siparişler; soldan: ısınma dönemi
    son = satis["InvoiceDate"].max()
    ilk = satis["InvoiceDate"].min()
    maske = (o["tarih"] <= son - pd.Timedelta(days=pencere)) & \
            (o["tarih"] >= ilk + pd.Timedelta(days=isinma))
    return o[maske].reset_index(drop=True)


# ------------------------------------------------------------- zaman bölmeleri
def zaman_bol(o: pd.DataFrame, test_baslangic: str, bosluk: int = IADE_PENCERESI):
    """Eğitim etiketleri test başlamadan kesinleşsin diye arada boşluk bırakır."""
    t = pd.Timestamp(test_baslangic)
    egitim = o[o["tarih"] < t - pd.Timedelta(days=bosluk)].reset_index(drop=True)
    test = o[o["tarih"] >= t].reset_index(drop=True)
    return egitim, test


def zaman_cv(tarih: pd.Series, n_kat: int = 4, bosluk: int = IADE_PENCERESI):
    """Genişleyen pencereli zaman serisi CV: [(eğitim_idx, doğrulama_idx), ...]."""
    tarih = tarih.reset_index(drop=True)
    sinirlar = tarih.quantile(np.linspace(0.4, 1.0, n_kat + 1)).to_list()
    katlar = []
    for i, (bas, son) in enumerate(zip(sinirlar[:-1], sinirlar[1:])):
        eg = np.flatnonzero(tarih < bas - pd.Timedelta(days=bosluk))
        ust = tarih <= son if i == n_kat - 1 else tarih < son
        katlar.append((eg, np.flatnonzero((tarih >= bas) & ust)))
    return katlar


# ------------------------------------------------------------------ puan kartı
def _sayi(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 100 or x == int(x) else f"{x:.3g}"


class PuanKarti(ClassifierMixin, BaseEstimator):
    """Ağaç tabanlı binning + WoE + lojistik regresyon -> 0-1000 puan."""

    def __init__(self, ozellikler=None, max_aralik=5, min_oran=0.05, C=1.0):
        self.ozellikler = ozellikler
        self.max_aralik = max_aralik
        self.min_oran = min_oran
        self.C = C

    def _kodla(self, x: pd.Series, f: str) -> np.ndarray:
        return np.searchsorted(self.kesimler_[f], x.to_numpy(dtype=float), side="left")

    def _etiketler(self, f: str) -> list[str]:
        k = [_sayi(v) for v in self.kesimler_[f]]
        if not k:
            return ["tümü"]
        return [f"<= {k[0]}"] + [f"({a}, {b}]" for a, b in zip(k[:-1], k[1:])] + [f"> {k[-1]}"]

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.ozellikler_ = list(self.ozellikler or X.columns)
        self.kesimler_, self.woe_, self.istatistik_ = {}, {}, {}
        for f in self.ozellikler_:
            agac = DecisionTreeClassifier(max_leaf_nodes=self.max_aralik,
                                          min_samples_leaf=self.min_oran, random_state=42)
            agac.fit(X[[f]].to_numpy(dtype=float), y)
            t = agac.tree_
            self.kesimler_[f] = np.sort(t.threshold[t.children_left != -1])
            kod = self._kodla(X[f], f)
            m = len(self.kesimler_[f]) + 1
            n = np.bincount(kod, minlength=m)
            kotu = np.bincount(kod, weights=y, minlength=m)
            # WoE = ln(P(aralık | iade) / P(aralık | iade değil))
            self.woe_[f] = np.log(((kotu + 0.5) / (y.sum() + 0.5)) /
                                  ((n - kotu + 0.5) / ((1 - y).sum() + 0.5)))
            self.istatistik_[f] = (n, kotu)

        self.model_ = LogisticRegression(C=self.C, max_iter=2000)
        self.model_.fit(self.transform(X), y)

        katki = {f: self.model_.coef_[0][j] * self.woe_[f]
                 for j, f in enumerate(self.ozellikler_)}
        aciklik = np.array([katki[f].max() - katki[f].min() for f in self.ozellikler_])
        # En büyük kalan yöntemi: özellik tavanlarının toplamı tam 1000 olur
        ham = 1000 * aciklik / aciklik.sum()
        tavan = np.floor(ham).astype(int)
        tavan[np.argsort(ham - tavan)[::-1][: 1000 - tavan.sum()]] += 1
        self.puanlar_ = {}
        for f, m, a in zip(self.ozellikler_, tavan, aciklik):
            oran = (katki[f].max() - katki[f]) / a if a > 0 else np.zeros_like(katki[f])
            self.puanlar_[f] = np.rint(m * oran).astype(int)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ham özellikleri WoE değerlerine çevirir."""
        return pd.DataFrame({f: self.woe_[f][self._kodla(X[f], f)]
                             for f in self.ozellikler_}, index=X.index)

    def araliklar(self, X: pd.DataFrame) -> pd.DataFrame:
        """Her değerin düştüğü aralığın etiketi (Apriori için)."""
        return pd.DataFrame({f: np.array(self._etiketler(f))[self._kodla(X[f], f)]
                             for f in self.ozellikler_}, index=X.index)

    def predict_proba(self, X):
        return self.model_.predict_proba(self.transform(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def puan_detay(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f: self.puanlar_[f][self._kodla(X[f], f)]
                             for f in self.ozellikler_}, index=X.index)

    def puan(self, X: pd.DataFrame) -> np.ndarray:
        """0 (en riskli) - 1000 (en güvenli)."""
        return self.puan_detay(X).sum(axis=1).to_numpy()

    def puan_tablosu(self) -> pd.DataFrame:
        satirlar = []
        for f in self.ozellikler_:
            n, kotu = self.istatistik_[f]
            for i, et in enumerate(self._etiketler(f)):
                satirlar.append({"ozellik": f, "aralik": et, "siparis": int(n[i]),
                                 "iade_%": 100 * kotu[i] / max(n[i], 1),
                                 "WoE": self.woe_[f][i], "puan": self.puanlar_[f][i]})
        return pd.DataFrame(satirlar)


# ------------------------------------------------------------------ harf notu
def not_esikleri(egitim_puanlari) -> list[float]:
    """Eğitim puan dağılımından: E=%10, D=%20, C=%30, B=%25, A=%15 (yaklaşık)."""
    return np.quantile(egitim_puanlari, [0.10, 0.30, 0.60, 0.85]).tolist()


def not_ver(puan, esikler):
    """puan <= e1 -> E, <= e2 -> D, <= e3 -> C, <= e4 -> B, üstü -> A."""
    sonuc = np.array(list("EDCBA"))[np.searchsorted(esikler, puan, side="left")]
    return sonuc.item() if np.ndim(puan) == 0 else sonuc
