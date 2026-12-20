# Oracle Cloud Always Free kurulum rehberi

Amaç: demoyu ücretsiz bir ARM sunucuda (4 çekirdek, 24 GB bellek) çalıştırmak.
Bu adımları **Numan kendisi** yapar: hesap, kart ve SSH anahtarı ona aittir; hiçbiri
Claude'a, sohbete ya da repoya yazılmaz.

Süre: ~45 dakika (hesap onayı bazen birkaç saat sürebilir).

## 0. Başlamadan önce bil
- **Kart yalnız kimlik doğrulama içindir.** Always Free kaynaklarından ücret alınmaz. Bankan kısa süreli küçük bir provizyon gösterebilir; geri düşer.
- **Hesabı "Pay As You Go"ya yükseltme.** Yükseltirsen sınırı aşan kullanım ücretlendirilebilir. Bizim bütçemiz 0 TL.
- **Ana bölge (Home Region) sonradan değişmez.** Türkiye'ye yakın olan **Germany Central (Frankfurt)** öneriyorum. Frankfurt'ta kapasite bulunamazsa Netherlands Northwest (Amsterdam) seçilebilir; ama bu seçim kalıcıdır, dikkatli seç.
- Uygulama uzun süre boşta kalırsa (7 gün boyunca işlemci, ağ ve bellek kullanımı %20'nin altında) Oracle boşta duran Always Free sunucuyu geri alabilir. Her şey git'te olduğu için sunucu bu rehberle yeniden kurulabilir.

## 1. Hesap aç
1. https://www.oracle.com/cloud/free/ adresinde **Start for free**.
2. Ülke: Türkiye, ad-soyad, e-posta. E-postadaki bağlantıyla doğrula.
3. Şifre, **Cloud Account Name** (ör. `numan-chatbot`), **Home Region**: Germany Central (Frankfurt).
4. Adres ve telefon (SMS kodu).
5. Kart bilgileri (kimlik doğrulama). Bazı sanal/ön ödemeli kartlar reddedilebilir.
6. "Your account is ready" e-postasını bekle, sonra https://cloud.oracle.com adresinden gir.

## 2. Bütçe uyarısı (güvenlik ağı)
Menü → **Billing & Cost Management → Budgets → Create Budget**: tutar 1 (USD), uyarı %50 ve %100, e-posta senin adresin.
Bir şey yanlışlıkla ücretli olursa hemen haberin olur.

## 3. SSH anahtarı (kendi bilgisayarında, PowerShell)
```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\oracle_chatbot
type $HOME\.ssh\oracle_chatbot.pub
```
`.pub` ile biten **açık** anahtarı bir sonraki adımda yapıştıracaksın. `oracle_chatbot` (uzantısız) özel anahtardır; kimseyle paylaşma.

## 4. Sunucuyu oluştur
Menü → **Compute → Instances → Create instance**
1. Name: `chatbot-demo`.
2. **Image**: Change image → *Canonical Ubuntu 24.04* (ARM/aarch64 sürümü otomatik gelir).
3. **Shape**: Change shape → *Ampere* → `VM.Standard.A1.Flex` → **4 OCPU, 24 GB**. Yanında "Always Free-eligible" yazmalı.
4. **Networking**: "Create new virtual cloud network" ve "Create new public subnet"; **Assign a public IPv4 address: Yes**.
5. **Add SSH keys**: "Paste public keys" → 3. adımdaki `.pub` içeriği.
6. **Boot volume**: 100 GB (ücretsiz toplam 200 GB).
7. **Create**. Durum *Running* olunca **Public IP address** değerini not al.

"Out of capacity for shape VM.Standard.A1.Flex" hatası ödeme sorunu değildir, bölgede o an boş ARM yoktur:
başka *Availability Domain* seç, 2 OCPU / 12 GB ile dene ya da birkaç saat sonra tekrar dene.

## 5. Web portlarını aç (80 ve 443)
1. Instance sayfası → Subnet bağlantısı → **Security Lists → Default Security List → Add Ingress Rules**:
   - Source CIDR `0.0.0.0/0`, IP Protocol TCP, Destination Port `80`
   - aynısı `443` için
2. Ubuntu'nun kendi güvenlik duvarı da kapalı tutar; sunucuya bağlanınca (6. adım):
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

## 6. Bağlan ve Docker'ı kur
```powershell
ssh -i $HOME\.ssh\oracle_chatbot ubuntu@<PUBLIC_IP>
```
Sunucuda:
```bash
sudo apt update && sudo apt -y upgrade
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu
exit
```
Tekrar bağlan, sonra:
```bash
docker run --rm hello-world
git clone https://github.com/numancirpan/chatbot.git
```

## 7. Buradan sonrası
Üretim dosyaları (`docker-compose.prod.yml`, HTTPS için Caddy, `.env.production.example`) günlük planlarda hazırlanıyor.
Onlar birleşince bu rehbere "8. Uygulamayı başlat" bölümü eklenecek.
Gemini anahtarının sunucuya nasıl konacağı: [gemini.md](gemini.md).

Bana yalnız şunları söylemen yeterli: sunucu *Running* oldu mu, seçtiğin bölge ve ARM mi yoksa yedek AMD mi alabildin.
Özel anahtarı, şifreni ve kart bilgisini asla gönderme.
