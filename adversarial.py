import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import os

def fgsm_attack(image, epsilon, data_grad):
    """FGSMによる敵対的ノイズの生成（ノイズ成分のみを返す）"""
    # 勾配の符号（Sign）を取得
    sign_data_grad = data_grad.sign()
    # ノイズ成分（符号 × 強度）を計算
    noise = epsilon * sign_data_grad
    return noise

def main():
    # 1. 攻撃対象モデルの準備（評価モード）
    model = models.mobilenet_v3_small(pretrained=True)
    model.eval()

    # 2. 画像の読み込みと前処理
    input_path = "data/sample.jpg"
    if not os.path.exists(input_path):
        print(f"エラー: {input_path} にテスト画像を用意してください。")
        return

    image = Image.open(input_path).convert('RGB')
    original_width, original_height = image.size
    
    # 処理用にテンソル化（リサイズ前とリサイズ後の両方を準備）
    to_tensor = transforms.ToTensor()
    original_tensor = to_tensor(image).unsqueeze(0) # [1, C, H, W] の元画像
    
    # モデルの入力サイズ（224x224）に合わせて縮小
    resize_transform = transforms.Resize((224, 224))
    input_tensor = resize_transform(original_tensor)
    
    # 画像テンソルの勾配追跡を有効化
    input_tensor.requires_grad = True

    # 3. 順伝播と損失の計算（ここでは仮にターゲットクラスを 0 とする）
    output = model(input_tensor)
    target = torch.tensor([0]) # 任意のクラスID
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)

    # 4. 逆伝播（モデルの重みではなく、入力画像に対する勾配を計算）
    model.zero_grad()
    loss.backward()

    # 画像の勾配を取得
    data_grad = input_tensor.grad.data

    # 5. 敵対的ノイズの生成（強度の調整）
    # ★ ここでノイズ量を調整します (例: 0.02 -> 0.01)
    epsilon = 0.001 
    noise_tensor = fgsm_attack(input_tensor, epsilon, data_grad)

    # 6. ノイズを元の画像サイズに引き伸ばして合成
    # ノイズだけを元のサイズにリサイズ (双一次補間)
    noise_resized = TF.resize(noise_tensor, [original_height, original_width], interpolation=TF.InterpolationMode.BILINEAR)
    
    # 元の高解像度画像に、引き伸ばしたノイズを加算
    perturbed_tensor = original_tensor + noise_resized
    
    # 画素値の範囲を [0, 1] に制限してクリッピング
    perturbed_tensor = torch.clamp(perturbed_tensor, 0, 1)

    # squeeze(0) でバッチ次元を削除し [C, H, W] にする
    perturbed_tensor = perturbed_tensor.squeeze(0)

    # 7. 変換結果の保存
    postprocess = transforms.ToPILImage()
    perturbed_image = postprocess(perturbed_tensor)
    
    os.makedirs("output", exist_ok=True)
    perturbed_image.save("output/sample_adversarial.png")
    print(f"敵対的ノイズ（ε={epsilon}）を付与し、元の画質を保ったまま output/sample_adversarial.png に保存しました。")

if __name__ == "__main__":
    main()