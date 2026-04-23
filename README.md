# 🏦 Kredi Kartı Dolandırıcılık Tespiti (Credit Card Fraud Detection)

**Geliştirici:** Şeyhmus Demircan  
**Kullanılan Teknolojiler:** Python, Pandas, Scikit-Learn, Seaborn  
**Makine Öğrenmesi Modeli:** Lojistik Regresyon (Logistic Regression)  

## 📌 Projenin İş Amacı (Business Value)
Bu proje, bankacılık sektöründeki en kritik problemlerden biri olan **kredi kartı dolandırıcılığını (fraud)** anlık olarak tespit etmeyi amaçlamaktadır. Projenin temel hedefi, saniyede gerçekleşen binlerce normal işlemin arasına gizlenmiş sahte işlemleri makine öğrenmesi algoritmaları ile yakalayarak:
1. Bankayı doğrudan finansal zarardan korumak,
2. **Yanlış alarmları (False Positives)** minimize ederek masum müşterilerin işlemlerinin reddedilmesini ve yaşanacak müşteri memnuniyetsizliğini önlemektir.

## 📊 Veri Seti ve Zorluklar
Projede, Eylül 2013'te Avrupalı kart sahipleri tarafından yapılan 284.807 işlemi içeren Kaggle veri seti kullanılmıştır. 
Verideki en büyük problem **Aşırı Dengesizliktir (Imbalanced Data)**. İşlemlerin sadece %0.17'si (492 adet) dolandırıcılıktır. Bu problem, **Under-Sampling (Alt-Örnekleme)** tekniği kullanılarak çözülmüş ve modelin taraflı öğrenmesi (overfitting) engellenmiştir.

## ⚙️ Model Performansı
Model, %20'lik test verisi üzerinde şu sonuçları vermiştir:
* **Genel Doğruluk (Accuracy):** %93+
* **Recall (Dolandırıcıları Yakalama Oranı):** %92+
* Lojistik Regresyon tercih edilerek modelin "Kara Kutu" olması engellenmiş, yöneticilere açıklanabilir (Explainable AI) bir karar destek sistemi sunulmuştur.