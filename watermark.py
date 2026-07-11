import cv2
import os
from imwatermark import WatermarkEncoder, WatermarkDecoder

def embed_watermark(input_path, output_path, secret_text):
    """画像に不可視透かしを付与する"""
    bgr = cv2.imread(input_path)
    if bgr is None:
        raise FileNotFoundError(f"画像が見つかりません: {input_path}")

    encoder = WatermarkEncoder()
    # 文字列をバイト列に変換してセット
    encoder.set_watermark('bytes', secret_text.encode('utf-8'))
    
    # DWT-DCTアルゴリズムで透かしを埋め込み
    bgr_encoded = encoder.encode(bgr, 'dwtDct')
    
    # 劣化を防ぐためPNG形式で保存
    cv2.imwrite(output_path, bgr_encoded)
    print(f"透かしを付与し、{output_path} に保存しました。")

def extract_watermark(image_path, text_length):
    """画像から不可視透かしを抽出する"""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"画像が見つかりません: {image_path}")

    # バイト長（文字数 * 8）を指定してデコーダーを初期化
    decoder = WatermarkDecoder('bytes', text_length * 8)
    watermark_bytes = decoder.decode(bgr, 'dwtDct')
    
    try:
        extracted_text = watermark_bytes.decode('utf-8')
        print(f"抽出された透かし: {extracted_text}")
        return extracted_text
    except UnicodeDecodeError:
        print("透かしのデコードに失敗しました。")
        return None

if __name__ == "__main__":
    input_image = "data/sample.jpg"
    output_image = "output/sample_watermarked.png"
    secret_data = "test_user_id_001"

    if os.path.exists(input_image):
        # 1. 透かし付与
        embed_watermark(input_image, output_image, secret_data)
        
        # 2. 透かし抽出（元の文字列長を渡す必要がある）
        extract_watermark(output_image, len(secret_data))
    else:
        print(f"テスト用画像を {input_image} に配置してください。")