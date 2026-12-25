"""Sipariş iade riski puan kartı: Streamlit arayüzü."""
import streamlit as st
import pandas as pd
from sklearn.metrics import roc_auc_score

import eticaret as et

SECILI = ["tutar", "max_birim_fiyat", "max_kalem_adedi",
          "onceki_iade_orani", "urun_gecmis_iade"]
ADLAR = {"tutar": "Sipariş tutarı (£)", "max_birim_fiyat": "En pahalı ürün (£)",
         "max_kalem_adedi": "Tek kalemde en yüksek adet",
         "onceki_iade_orani": "Müşterinin geçmiş iade oranı",
         "urun_gecmis_iade": "Ürünlerin geçmiş iade oranı"}

st.set_page_config(page_title="İade Riski Puan Kartı", page_icon="📦")


@st.cache_resource(show_spinner="Model ilk açılışta eğitiliyor (yaklaşık 1 dakika)...")
def model_kur():
    satis, iptal, _ = et.temizle(et.veri_oku("veri/online_retail_II.csv.gz"))
    satis, _ = et.iade_eslestir(satis, iptal)
    egitim, test = et.zaman_bol(et.siparis_tablosu(satis), "2011-06-01")
    kart = et.PuanKarti(SECILI).fit(egitim, egitim.iade)
    esikler = et.not_esikleri(kart.puan(egitim))
    auc = roc_auc_score(test.iade, kart.predict_proba(test)[:, 1])
    test = test.assign(nt=et.not_ver(kart.puan(test), esikler))
    notlar = (100 * test.groupby("nt").iade.mean()).reindex(list("ABCDE"))
    return kart, esikler, auc, notlar


kart, esikler, auc, notlar = model_kur()

st.title("Sipariş iade riski")
st.write("Sipariş bilgilerini girin; 0 en riskli, 1000 en güvenli puandır.")
skor_sekmesi, kart_sekmesi = st.tabs(["Sipariş puanla", "Puan kartı ve başarı"])

with skor_sekmesi:
    sol, sag = st.columns(2)
    tutar = sol.number_input(ADLAR["tutar"], 0.0, value=300.0, step=10.0)
    fiyat = sag.number_input(ADLAR["max_birim_fiyat"], 0.0, value=8.0, step=0.5)
    adet = sol.number_input(ADLAR["max_kalem_adedi"], 1, value=24)
    urun = sag.slider(ADLAR["urun_gecmis_iade"] + " (%)", 0.0, 10.0, 1.6, 0.1)
    yeni = st.checkbox("Müşterinin ilk siparişi")
    gecmis = st.slider(ADLAR["onceki_iade_orani"] + " (%)", 0, 100, 10, disabled=yeni)

    siparis = pd.DataFrame([{
        "tutar": tutar, "max_birim_fiyat": fiyat, "max_kalem_adedi": adet,
        "onceki_iade_orani": -1 if yeni else gecmis / 100,
        "urun_gecmis_iade": urun / 100,
    }])
    puan = int(kart.puan(siparis)[0])
    harf = et.not_ver(puan, esikler)

    a, b, c = st.columns(3)
    a.metric("Güven puanı", puan)
    b.metric("Risk notu", harf)
    c.metric("Bu notta iade oranı", f"%{notlar[harf]:.1f}")
    st.progress(puan / 1000)

    detay = kart.puan_detay(siparis).iloc[0]
    st.subheader("Puan nereden geldi?")
    st.dataframe(pd.DataFrame({
        "Özellik": [ADLAR[f] for f in SECILI],
        "Aralık": kart.araliklar(siparis).iloc[0].values,
        "Puan": detay.values,
        "En yüksek": [int(kart.puanlar_[f].max()) for f in SECILI],
    }), hide_index=True)

with kart_sekmesi:
    st.metric("Test ROC-AUC (Haziran–Kasım 2011)", f"{auc:.3f}")
    st.subheader("Nota göre gerçekleşen iade oranı (%)")
    st.bar_chart(notlar)
    st.subheader("Puan tablosu")
    tablo = kart.puan_tablosu()
    tablo["ozellik"] = tablo["ozellik"].map(ADLAR)
    st.dataframe(tablo.round(2), hide_index=True)
