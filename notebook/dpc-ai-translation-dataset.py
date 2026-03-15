import os
import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm



data = pd.read_csv("/kaggle/input/deep-past-initiative-machine-translation/published_texts.csv")



# translit_orig, transliteration, obverse_english, reverse_english, obverse_akkadian, reverse_akkadian

def extract_page_index(url):
    return url_org.split("/")[-1].split("?")[-1].split("=")[-1]


def parse_and_extract_html_str(html_str: str):
    soup = BeautifulSoup(html_str['html'], "html.parser")
    tablet = {}
    
    # Iterate over Obverse / Reverse sections
    for section in soup.select("section.textarea"):
        side = section.find("h1").get_text(strip=True).lower()  # obverse / reverse
        if side not in ['obverse', 'reverse']:
            continue
    
        akk = section.select_one("div.lang-akk")
        eng = section.select_one("div.lang-ml_en")
    
        akk_text = " ".join(
            span.get_text(strip=True)
            for span in akk.select("span.line")
        ) if akk else ""
    
        eng_text = " ".join(
            span.get_text(strip=True)
            for span in eng.select("span.line")
        ) if eng else ""
    
        tablet[f"{side}_akkadian"] = akk_text
        tablet[f"{side}_english"] = eng_text
    return tablet

mem = dict()
result = []
err_cnt = 0
for _, row in tqdm(data.iterrows()):
    # 'https://aicuneiform.com/search?q=P358506'
    url_org = str(row["AICC_translation"])
    page_index = extract_page_index(url_org)
    prefix_digit = page_index[:4].lower() # P358
    fetch_url = os.path.join("https://aicuneiform.com/p", f"{prefix_digit}.json")
    
    print(page_index, fetch_url)
    try:
        if page_index in mem:
            print("index exists in memory")
            html_str = mem[page_index]
            tablet = parse_and_extract_html_str(html_str)
        else:
            response = requests.get(fetch_url)
            if response.status_code == 200:
                resp_json = response.json()
                # save results
                mem = mem | resp_json
                html_str = resp_json[page_index]
                tablet = parse_and_extract_html_str(html_str)
            else:
                print("err:", response)
                tablet = dict()
        tablet["transliteration_orig"] = row['transliteration_orig']
        tablet["transliteration"] = row['transliteration']
        tablet['url_org'] = str(row["AICC_translation"])
        if len(tablet) == 7:
            result.append(tablet)
    except Exception as e:
        print("Error processiong:", page_index, e)

res_df = pd.DataFrame(result)
res_df.shape



res_df.shape



res_df.to_csv("akkadian_extra_df.csv", index=False)


