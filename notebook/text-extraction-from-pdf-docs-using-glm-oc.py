# # Introduction
# 
# > The biggest and heartful thanks to [MPWARE](https://www.kaggle.com/mpware) for starting a thread on OCR experiments with The Assur-nada Archive (Larsen 2002), sharing [their results as a public dataset](https://www.kaggle.com/datasets/mpware/dpc-larsen), starting the discussion ([Any luck with letters from Larsen PDF?](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/670040)) and being an inspiration for using the GLM-OCR model. Without all of the above this work would not be possible.
# 
# My deepest hope is that by making this notebook public, more people get their hands on a tool to retrieve the transliterations/translations. If you do, please consider sharing your results. We can work better and faster as a community.
# 
# The following notebook constitutes a minimum working example for anyone attempting to OCR the PDF documents for the [Deep Past Challenge](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/overview) by using nothing more than a T4 machine provided by Kaggle. The code base was created with the help of Gemini 3 on Google Colab. It is not the cleanest, not the prettiest but I strived to make it leaner and faster than it would be for loading an entire page. Current output is pretty good and typically needs only a bit of manual work to be fully compliant.
# 
# This code can be greatly improved in terms of parallel use of T4 machines, PDF preprocessing and output cleaning/post-processing.
# 
# ## Base model
# This model uses a fine-tuned version of zai-org/GLM-OCR, more precisely unsloth/GLM-OCR. 
# 
# ## Known issues
# The GLM-OCR struggles to capture emphatic s (ṣ) and t (ṭ), and sometimes even vowels. It will typically use HTML tags for sub/superscripts (`<sub></sub>` and `<sup></sup>`) but may use LaTeX notation as well (e.g., ` $ gu_{5} $ ` for `gu₅`). It's also not consitent about it, so be on the lookout.
# 
# ## Output format
# The OCR result is a list of translations for each block. This is intentional and is meant to be the most general to work with most PDF documents. In some cases like The Assur-nada Archive (Larsen 2002) the transliterations form a leftmost column, while translations for a right-most column. For such cases it is trivial to use the extracted block position metadata (saved to a `metadata.csv` file) to filter out the transliteration/translation blocks and re-arrange/join the text. It is not the case for the AKT series, for which the both transliterations and translations come after one another and occupy the full width (at least for AKT 1990; I have not checked all of them).
# 
# ## Final remarks
# Good luck with the OCR!



# # Download and install the necessary packages



!pip install -U git+https://github.com/huggingface/transformers.git
!pip install pymupdf
!pip install numba

!apt-get install poppler-utils
!pip install pytesseract opencv-python pdf2image pillow numpy
!pip install pylatexenc



# # Download the unsloth/GLM-OCR LLM model



!git clone https://huggingface.co/unsloth/GLM-OCR ./unsloth/GLM-OCR



# # Handle the imports



import glob
# import math
import io
import shutil
import os
import csv
import json
import requests

import cv2
from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_path
import numpy as np
import pytesseract
from pytesseract import Output
import pymupdf

from tqdm.notebook import tqdm

import matplotlib.pyplot as plt

import torch
from numba import cuda
from transformers import AutoProcessor, AutoModelForImageTextToText

from pylatexenc.latex2text import LatexNodes2Text



# # Initialize the constants



larsen_pdf='/kaggle/input/old-assyrian-grammars-and-other-resources/Larsen 2002 - The Assur-nada Archive. PIHANS 96 2002.pdf'
akt_1_1990_pdf='/kaggle/input/datasets/deeppast/old-assyrian-kltepe-tablets-in-pdf/AKT 1 1990.pdf'
LibertinusMathRegular_font = 'https://github.com/googlefonts/libertinus/raw/refs/heads/main/fonts/ttf/LibertinusMath-Regular.ttf'



# # Download the font



font = requests.get(LibertinusMathRegular_font).content
with open("/kaggle/working/LibertinusMath-Regular.ttf", mode='wb') as f:
    f.write(font)




# # Define the functions



def get_pdf_page_image(pdf_path, page_number, dpi=300):
    """Extracts a page from a PDF as a PIL Image."""
    try:
        doc = pymupdf.open(pdf_path)
        # PyMuPDF is 0-indexed
        page = doc.load_page(page_number - 1)
        pix = page.get_pixmap(dpi=dpi)
        img_data = pix.tobytes("png")
        return Image.open(io.BytesIO(img_data))
    except Exception as e:
        print(f"PyMuPDF failed, falling back to pdf2image: {e}")
        try:
            images = convert_from_path(pdf_path, first_page=page_number, last_page=page_number, dpi=dpi)
            return images[0]
        except Exception as e2:
            print(f"pdf2image failed: {e2}")
            return None



def extract_fields_mod(pdf_path, page_num, output_dir, psm=3, show_bounds=True):
    # Setup Output Directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # 1. Load Image
    pil_img = get_pdf_page_image(pdf_path, page_num)
    if pil_img is None:
        print("Error: Could not load image.")
        return None

    img = np.array(pil_img)
    # Handle Grayscale
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # Prepare inverted binary image for ink detection (Text=255, Bg=0)
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, bin_inv = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_img, w_img = bin_inv.shape

    # --- Preprocessing for Tesseract (Adaptive Threshold) ---
    # Use img_gray as input (must be single channel uint8)
    img = cv2.adaptiveThreshold(img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)

    # 2. Tesseract Layout Analysis
    print("Running Tesseract layout analysis...")
    custom_config = r'' + f'--psm {psm}'
    try:
        d = pytesseract.image_to_data(img, config=custom_config, output_type=Output.DICT)
    except Exception as e:
        print(f"Tesseract Error: {e}")
        return

    # 3. Group Text into Fields
    # Group by (Block, Para, Line) to respect column splits
    lines_map = {}
    n_boxes = len(d['level'])

    for i in range(n_boxes):
        if d['level'][i] != 5: # Word level
            continue
        text = d['text'][i].strip()
        if not text:
            continue

        key = (d['block_num'][i], d['par_num'][i], d['line_num'][i])

        if key not in lines_map:
            lines_map[key] = []

        lines_map[key].append({
            'left': d['left'][i],
            'top': d['top'][i],
            'width': d['width'][i],
            'height': d['height'][i]
        })

    raw_fields = []
    for key, boxes in lines_map.items():
        x1 = min(b['left'] for b in boxes)
        y1 = min(b['top'] for b in boxes)
        x2 = max(b['left'] + b['width'] for b in boxes)
        y2 = max(b['top'] + b['height'] for b in boxes)
        raw_fields.append((x1, y1, x2 - x1, y2 - y1))

    # 4. Refine Fields: Expand borders if cutting through ink
    refined_fields = []
    for (x, y, w, h) in raw_fields:
        # Calculate max pixel value for half-height along the entire length
        mid_y = min(max(y + h // 2, 0), h_img - 1)
        mid_row = bin_inv[mid_y, x:x+w]

        if len(mid_row) == 0:
            refined_fields.append((x, y, w, h))
            continue

        max_px_val = np.max(mid_row)

        # If the center line has no ink (value 0), do not expand
        if max_px_val == 0:
            refined_fields.append((x, y, w, h))
            continue

        cur_x, cur_y, cur_w, cur_h = x, y, w, h

        # --- TIGHTENING LOGIC: Shrink box to fit text ---
        # Top
        while cur_h > 1:
            check_row = bin_inv[cur_y, cur_x : cur_x + cur_w]
            if not np.any(check_row == max_px_val):
                cur_y += 1
                cur_h -= 1
            else:
                break

        # Bottom
        while cur_h > 1:
            check_row = bin_inv[cur_y + cur_h - 1, cur_x : cur_x + cur_w]
            if not np.any(check_row == max_px_val):
                cur_h -= 1
            else:
                break

        # Left
        while cur_w > 1:
            check_col = bin_inv[cur_y : cur_y + cur_h, cur_x]
            if not np.any(check_col == max_px_val):
                cur_x += 1
                cur_w -= 1
            else:
                break

        # Right
        while cur_w > 1:
            check_col = bin_inv[cur_y : cur_y + cur_h, cur_x + cur_w - 1]
            if not np.any(check_col == max_px_val):
                cur_w -= 1
            else:
                break

        # --- EXPANSION LOGIC ---
        # Recursively increase border by 2px (max 10px)
        max_add = 10
        step_size = 2

        # Top
        for _ in range(0, max_add, step_size):
            if cur_y <= 0: break
            check_row = bin_inv[cur_y, cur_x : cur_x + cur_w]
            if np.any(check_row == max_px_val):
                step = min(step_size, cur_y)
                cur_y -= step
                cur_h += step
            else:
                break

        # Bottom
        for _ in range(0, max_add, step_size):
            if cur_y + cur_h >= h_img: break
            check_row = bin_inv[cur_y + cur_h - 1, cur_x : cur_x + cur_w]
            if np.any(check_row == max_px_val):
                step = min(step_size, h_img - (cur_y + cur_h))
                cur_h += step
            else:
                break

        # Left
        for _ in range(0, max_add, step_size):
            if cur_x <= 0: break
            check_col = bin_inv[cur_y : cur_y + cur_h, cur_x]
            if np.any(check_col == max_px_val):
                step = min(step_size, cur_x)
                cur_x -= step
                cur_w += step
            else:
                break

        # Right
        for _ in range(0, max_add, step_size):
            if cur_x + cur_w >= w_img: break
            check_col = bin_inv[cur_y : cur_y + cur_h, cur_x + cur_w - 1]
            if np.any(check_col == max_px_val):
                step = min(step_size, w_img - (cur_x + cur_w))
                cur_w += step
            else:
                break

        refined_fields.append((cur_x, cur_y, cur_w, cur_h))

    # 5. Sort Fields (Top-to-Bottom, then Left-to-Right)
    refined_fields.sort(key=lambda box: (box[1] // 20, box[0]))

    # 6. Process: Save & visualize
    vis_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) # Create BGR for visualization since img is now gray/binary

    csv_path = os.path.join(output_dir, "metadata.csv")
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['page_num', 'field_num', 'x', 'y', 'w', 'h']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        writer.writerow({'page_num': page_num, 'field_num': -1, 'x': 0, 'y': 0, 'w': img.shape[1], 'h': img.shape[0]})

        for idx, (x, y, w, h) in enumerate(refined_fields):
            # Save crop
            filename = f"p-{page_num}_f-{idx}.png"
            filepath = os.path.join(output_dir, filename)
            crop = img[y:y+h, x:x+w]
            cv2.imwrite(filepath, crop)

            # Save metadata
            writer.writerow({'page_num': page_num, 'field_num': idx, 'x': x, 'y': y, 'w': w, 'h': h})

            if show_bounds:
                # Visualize: Box
                cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Visualize: Label (Outside Right-Side Corner)
                label_text = f"f-{idx}"
                label_x = x + w + 5
                label_y = y + 15
                cv2.putText(vis_img, label_text, (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    print(f"Extracted {len(refined_fields)} fields using PyTesseract to '{output_dir}'.")
    print(f"Metadata saved to {csv_path}")

    # Display
    plt.figure(figsize=(12, 16))
    plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f"Page {page_num} Fields (Tesseract) - Expanded")
    plt.show()



def batch_process_glm_ocr(input_dir, model=None, processor=None, model_path="unsloth/GLM-OCR"):
    """
    Batch process images using unsloth/GLM-OCR.
    Returns a dictionary {filename_no_ext: recognized_text}.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model if not provided
    if model is None or processor is None:
        print(f"Loading model from {model_path}...")
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False
        )

    results = {}
    image_files = sorted(glob.glob(os.path.join(input_dir, "*.png")))

    print(f"Processing {len(image_files)} images from '{input_dir}' using {device}...")

    for img_path in tqdm(image_files, desc="OCR Processing"):
        filename = os.path.basename(img_path)
        key, _ = os.path.splitext(filename)

        try:
            # Convert image to greyscale
            image = Image.open(img_path).convert("L")

            # GLM-OCR Chat Template
            messages=[]
            messages.append( {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Text Recognition:"}
                    ]
            })

            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            ).to(model.device)
            
            # Generate text
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1024)

            # Decode output
            generated_text = processor.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

            results[key] = generated_text

        except Exception as e:
            print(f"Error processing {filename}: {e}")
            results[key] = ""

    return results



# # Break the PDF into smaller blocks
# This is essential for faster image processing and lower GPU consumption.



# ## The Assur-nada Archive (Larsen 2002)



# Constants
PDF_FILEPATH = larsen_pdf
PAGE_NUMBER = 73
RAW_EXTRACTED_LINES = "/kaggle/working/extracted_fields_mod"

# Run
extract_fields_mod(PDF_FILEPATH,
                   PAGE_NUMBER,
                   RAW_EXTRACTED_LINES,
                   psm=11,
                   show_bounds=True)



# ## Assyrian Kultepe Tablets (AKT 1990)



# Constants
PDF_FILEPATH = akt_1_1990_pdf
PAGE_NUMBER = 34
RAW_EXTRACTED_LINES_AKT = "/kaggle/working/extracted_fields_mod_akt_1_1990"

# Run
extract_fields_mod(PDF_FILEPATH,
                   PAGE_NUMBER,
                   RAW_EXTRACTED_LINES_AKT,
                   psm=11,
                   show_bounds=True)



# # Use unsloth/GLM-OCR model to OCR the extracted blocks of text



# ## The Assur-nada Archive (Larsen 2002)



MODEL_HF_PATH='unsloth/GLM-OCR'

ocr_results_raw = batch_process_glm_ocr(input_dir=RAW_EXTRACTED_LINES,
                                        model=None,
                                        processor=None,
                                        model_path=MODEL_HF_PATH)



# ## Assyrian Kultepe Tablets (1990)



MODEL_HF_PATH='unsloth/GLM-OCR'

ocr_results_raw_akt = batch_process_glm_ocr(input_dir=RAW_EXTRACTED_LINES_AKT,
                                        model=None,
                                        processor=None,
                                        model_path=MODEL_HF_PATH)



# # Reconstruct the page using the OCR-ed blocks of text



def reconstruct_page_text(metadata_csv_path, ocr_results, output_filename=None):
    # 1. Load Metadata
    fields = []
    if os.path.exists(metadata_csv_path):
        with open(metadata_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                fields.append(row)
    else:
        print(f"Error: Metadata file {metadata_csv_path} not found.")
        return None

    # 2. Determine Page Size
    w, h = int(fields[0]['w']), int(fields[0]['h'])

    # Create white canvas (RGB for PIL)
    pil_image = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(pil_image)
    
    selected_font='./LibertinusMath-Regular.ttf'
    

    if not selected_font:
        print("Warning: No suitable TTF font found. Using default PIL font (bitmap, unicode support poor).")

    for field in fields[1:]:
        # Parse metadata
        page_num = field['page_num']
        field_idx = field['field_num']
        x, y, w, h = int(field['x']), int(field['y']), int(field['w']), int(field['h'])

        # Retrieve Text
        base_key = f"p-{page_num}_f-{field_idx}"
        pre_key = f"{base_key}"

        text = ""
        if isinstance(ocr_results, dict):
            text = ocr_results.get(base_key, ocr_results.get(pre_key, ""))
            if '$' in text:
                text = LatexNodes2Text().latex_to_text(text)
            elif ('<sup>' in text) & ('</sup>' in text):
                text = text.replace('<sup>', '^').replace('</sup>', '')
            elif ('<sub>' in text) & ('</sub>' in text):
                text = text.replace('<sub>', '_').replace('</sub>', '')

        if not text:
            continue

        # Draw Box (faintly)
        draw.rectangle([x, y, x+w, y+h], outline=(220, 220, 220), width=1)

        if selected_font:
            # Estimate Font Scale
            # 1. Measure at arbitrary size
            test_size = 20
            font = ImageFont.truetype(selected_font, test_size)

            # Get text size
            try:
                left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
                tw = right - left
                th = bottom - top
            except AttributeError:
                # Fallback for older PIL
                tw, th = font.getsize(text)

            if tw == 0 or th == 0:
                 continue

            # Calculate scaling
            scale_w = w / tw
            scale_h = h / th
            scale = min(scale_w, scale_h)

            # Apply scale to font size
            new_size = int(test_size * scale)
            if new_size < 8: new_size = 8 # Minimum readable size

            font = ImageFont.truetype(selected_font, new_size)

            # Recalculate size for centering
            try:
                left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
                tw_final = right - left
                th_final = bottom - top
            except:
                tw_final, th_final = font.getsize(text)

            # Center
            text_x = x + (w - tw_final) // 2
            text_y = y + (h - th_final) // 2

            draw.text((text_x, text_y), text, font=font, fill=(0, 0, 0))
        else:
             draw.text((x, y), text, fill=(0,0,0)) # Default font

    # Convert to NumPy for compatibility (RGB)
    canvas_rgb = np.array(pil_image)

    if output_filename:
        # Convert RGB to BGR for OpenCV saving
        canvas_bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_filename, canvas_bgr)

    return canvas_rgb



# ## Larsen 2002 - The Assur-nada Archive



# Usage
csv_path = "extracted_fields_mod/metadata.csv"

reconstruction = reconstruct_page_text(csv_path,
                                       ocr_results_raw,
                                       "reconstructed_page.png")

plt.figure(figsize=(15, 20))
plt.imshow(reconstruction)
plt.axis('off')
plt.title("Reconstructed OCR Text (PIL/Serif)")
plt.show()



# ## Assyrian Kultepe Tablets (1990)



# Usage
csv_path = "extracted_fields_mod_akt_1_1990/metadata.csv"

reconstruction = reconstruct_page_text(csv_path,
                                       ocr_results_raw_akt,
                                       "reconstructed_page_akt.png")

plt.figure(figsize=(15, 20))
plt.imshow(reconstruction)
plt.axis('off')
plt.title("Reconstructed OCR Text (PIL/Serif)")
plt.show()






