import os
import time
import tkinter as tk
from tkinter import filedialog
from urllib.parse import quote
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# ---------------- அமைப்புகள் (Settings) ----------------
EXAM_NAME = "TNPSC Mock Test"          # தேவைப்பட்டால் தேர்வு பெயரை மாற்றலாம்
MARKS_PER_Q = 1.5                      # ஒரு கேள்விக்கான மதிப்பெண்
EXTRA_NOTE = ""                        # கூடுதல் செய்தி (Optional)
GAP_SEC = 3                            # ஒருவருக்கு அனுப்பிய பின் அடுத்தவருக்குச் செல்லும் இடைவெளி
LOG_FILE = "sent_log.txt"              # அனுப்பிய எண்களைச் சேமிக்கும் கோப்பு
PROFILE_DIR = "whatsapp_bot_profile"   # WhatsApp Login சேமிக்கப்படும் தனி Folder
# --------------------------------------------------------


def clean_indian_phone(raw_val):
    s = str(raw_val or "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    digits = "".join(ch for ch in s if ch.isdigit())
    return f"91{digits[-10:]}" if len(digits) >= 10 else ""


def load_sent_phones():
    if not os.path.exists(LOG_FILE):
        return set()
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def mark_phone_sent(phone):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(phone + "\n")


def pick_csv_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="உங்கள் OMR Results CSV கோப்பைத் தேர்ந்தெடுக்கவும்",
        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
    )
    root.destroy()
    return file_path


def build_message(row, idx):
    rank = row.get("Rank", idx)
    reg_no = str(row.get("Reg No", "")).strip()
    name = str(row.get("Candidate Name", "")).strip() or "Candidate"
    exam_date = str(row.get("Exam Date", "")).strip()
    total_q = int(float(row.get("Total Questions", 200) or 200))
    max_marks = round(total_q * MARKS_PER_Q, 2)
    marks = row.get("Total Marks", 0)
    correct = row.get("Correct", 0)
    wrong = row.get("Total Incorrect", row.get("Wrong", 0))
    unanswered = row.get("Unanswered", 0)

    date_line = f"*Exam Date:* {exam_date}\n" if exam_date else ""
    reg_line = f"*Reg No:* {reg_no}\n" if reg_no else ""
    note_line = f"\n_{EXTRA_NOTE.strip()}_" if EXTRA_NOTE.strip() else ""

    return (
        f"*District Employment & Career Guidance Centre, Coimbatore - 29*\n"
        f"*Exam:* {EXAM_NAME}\n"
        f"{date_line}"
        f"{reg_line}"
        f"*Name:* {name}\n"
        f"*Rank:* {rank}\n"
        f"*Marks:* {marks} / {max_marks}\n"
        f"Correct: {correct} | Wrong: {wrong} | Unanswered: {unanswered}"
        f"{note_line}"
    )


def start_background_browser():
    abs_profile = os.path.abspath(PROFILE_DIR)
    os.makedirs(abs_profile, exist_ok=True)

    options = Options()
    options.add_argument(f"--user-data-dir={abs_profile}")
    options.add_argument("--disable-notifications")
    options.add_experimental_option("excludeSwitches", ["enable-logging"])

    driver = webdriver.Chrome(options=options)
    driver.get("https://web.whatsapp.com")
    return driver


def wait_for_whatsapp_login(driver):
    print("\nWhatsApp Web திறக்கப்பட்டுள்ளது...")
    print("முதல் முறை என்றால் மட்டும் இந்தப் புதிய Chrome Window-ல் QR Code ஸ்கேன் செய்யவும்.")
    WebDriverWait(driver, 180).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, '#pane-side, div[contenteditable="true"]'))
    )
    print("✅ Login உறுதி செய்யப்பட்டது! இப்போது நீங்கள் வேறு Window/Tab-க்குச் சென்று உங்கள் வேலைகளைச் செய்யலாம்.")


def send_single_message(driver, phone, msg):
    url = f"https://web.whatsapp.com/send?phone={phone}&text={quote(msg)}"
    driver.get(url)

    end_time = time.time() + 25
    while time.time() < end_time:
        # தவறான எண் (Invalid Phone Number) எச்சரிக்கை வந்தால் தவிர்க்க
        invalid_dialogs = driver.find_elements(
            By.XPATH, '//*[contains(text(), "Phone number shared via url is invalid")]'
        )
        if invalid_dialogs:
            return False, "Invalid WhatsApp Number"

        # Send பட்டன் வந்தவுடன் பின்னணியிலேயே கிளிக் செய்யும்
        send_btns = driver.find_elements(
            By.CSS_SELECTOR, 'button[aria-label="Send"], span[data-icon="send"]'
        )
        if send_btns:
            time.sleep(0.8)
            driver.execute_script("arguments[0].click();", send_btns[0])
            return True, "Sent"

        # மாற்று வழி: Message பெட்டியில் Enter அனுப்புதல்
        msg_boxes = driver.find_elements(By.CSS_SELECTOR, 'footer div[contenteditable="true"]')
        if msg_boxes and msg_boxes[0].text.strip():
            time.sleep(0.8)
            msg_boxes[0].send_keys(Keys.ENTER)
            return True, "Sent"

        time.sleep(0.5)

    return False, "Timeout"


def main():
    csv_path = pick_csv_file()
    if not csv_path:
        print("எந்த CSV கோப்பும் தேர்ந்தெடுக்கப்படவில்லை. வெளியேறுகிறது.")
        return

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    sent_phones = load_sent_phones()

    queue = []
    for idx, row in df.iterrows():
        phone = clean_indian_phone(row.get("Mobile No", ""))
        if not phone or phone in sent_phones:
            continue
        name = str(row.get("Candidate Name", "")).strip() or "Candidate"
        msg = build_message(row, idx + 1)
        queue.append({"phone": phone, "name": name, "msg": msg})

    if not queue:
        print("அனுப்ப வேண்டிய புதிய மாணவர்கள் யாரும் இல்லை (அனைவருக்கும் ஏற்கனவே அனுப்பப்பட்டுவிட்டது).")
        return

    print(f"\nமொத்தம் {len(queue)} மாணவர்களுக்கு பின்னணியில் (Background) அனுப்பத் தயார்.")
    driver = start_background_browser()

    try:
        wait_for_whatsapp_login(driver)

        for i, item in enumerate(queue, start=1):
            ok, status = send_single_message(driver, item["phone"], item["msg"])
            if ok:
                mark_phone_sent(item["phone"])
                print(f"[{i}/{len(queue)}] ✅ அனுப்பப்பட்டது: {item['name']} ({item['phone']})")
            else:
                print(f"[{i}/{len(queue)}] ⚠️ தவிர்க்கப்பட்டது ({status}): {item['name']} ({item['phone']})")

            time.sleep(GAP_SEC)

        print("\n🎉 முடிந்தது! அனைத்து மாணவர்களுக்கும் அனுப்பி முடிக்கப்பட்டது.")
    finally:
        time.sleep(3)
        driver.quit()


if __name__ == "__main__":
    main()
