/**
 * Deneme modu: site ?deneme=1 ile açıldıysa bu sekmenin soru ve yanıtları sunucuda kaydedilmez, böylece ekibin
 * denemeleri paneldeki cevaplanma oranını bozmaz. Adres çubuğunda durduğu için sayfa yenilenince sürer,
 * başka sekmeye geçmez. Beğeni ve notlar elle gönderildiği için deneme modunda da kaydedilir.
 */
export const isTrial = () => new URLSearchParams(window.location.search).get("deneme") === "1";
