import os
import matplotlib.pyplot as plt
import numpy as np

import joblib   # 모델 불러오기 위해서 

import librosa #wav파일 MFCC추출
from sklearn.preprocessing import StandardScaler #스케일링

from sklearn.metrics import roc_curve, auc
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  #그래프, 혼동행렬


# 테스트 데이터 metadata 경로 지정
test_metadata_path = '2501ml_data/label/test_label.txt'

#테스트 데이터 경로 지정
test_data_path = '2501ml_data/test'

#테스트 데이터의 음성 파일과 레이블을 저장할 리스트 초기화
test_file_names = []
test_x = []
test_y = []

with open(test_metadata_path, 'r') as f:
    #각 줄을 읽어와서 음성 파일 경로와 레이블을 분리
    for line in f:
        # 각 줄은 화자, 파일 이름, 라벨로 구성되어 있음
        spk, file_name, _, _, label = line.strip().split(' ')
        
        # wav 경로
        wav_path = os.path.join(test_data_path, file_name)
        
        y, sr = librosa.load(wav_path, sr=16000)
         
        # MFCC, MFCC delta, MFCC delta-delta 추출
        mfcc = librosa.feature.mfcc(y=y,sr=sr,n_mfcc=90)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        # 스케일링
        scaler = StandardScaler()
        mfcc_scaled = scaler.fit_transform(mfcc)   # mfcc특징만 스케일링

        # MFCC 스케일링, MFCC delta, MFCC delta-delta를 하나의 배열로 결합
        mfcc_combined = np.concatenate((mfcc_scaled, mfcc_delta, mfcc_delta2), axis=0)
        
        # 패딩(고정길이 맞추기)-> mfcc_combined의  20으로 맞추기 위해 부족하면 0 으로, 넘치면 앞쪽 자르기 (고정길이 20으로 )
        pad2d = lambda a, l: np.pad(a, ((0, 0), (0, l - a.shape[1])), mode='constant') if a.shape[1] < l else a[:, :l]
        mfcc_combined = pad2d(mfcc_combined, 20)
        
        # Flatten
        mfcc_flat = mfcc_combined.flatten()
        
        # 테스트 데이터는 x에 저장  
        test_x.append(mfcc_flat)

        # 라벨은 Y에 저장
        test_y.append(label)

        # 테스트 데이터 파일 이름 저장
        test_file_names.append(file_name)


test_x = np.array(test_x)
test_y = np.array(test_y)


# 모델 불러오기.
class SUMModel:
    def __init__(self, pca, gmm_real, gmm_fake, config):
        self.pca = pca
        self.gmm_real = gmm_real
        self.gmm_fake = gmm_fake
        self.config = config
model = joblib.load('model.pkl')


# PCA 적용
test_x_pca = model.pca.transform(test_x)   

# GMM 확률 점수 계산
ll_real = model.gmm_real.score_samples(test_x_pca)
ll_fake = model.gmm_fake.score_samples(test_x_pca)

# 확률 차이 및 정규화
ll_diff = (ll_real - ll_fake - np.mean(ll_real - ll_fake)) / (np.std(ll_real - ll_fake))


# 임계값 기반 분류
final_th = model.config['Threshold']
y_pred = ['Real' if d >  final_th else 'Fake' for d in ll_diff]


#AUC 계산 및 출력
binary_test_y = np.array([1 if y == 'Real' else 0  for y in test_y])
fpr, tpr, thresholds = roc_curve(binary_test_y, ll_diff)
auc = auc(fpr, tpr)
print(f"AUC: {auc:.4f}")

# ROC Curve 시각화
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curv")
plt.legend()
plt.grid(True)
plt.show()

# 로그우도 차이 히스토그램
plt.figure(figsize=(12, 6))
for label, color in zip(['Real', 'Fake'], ['blue', 'red']):
    idx = np.array(test_y) == label
    plt.hist(ll_diff[idx], bins=50, alpha=0.5, color=color, label=label)

plt.axvline(x=final_th, color='k', linestyle='--', label=f'Threshold = {final_th:.4f}')
plt.xlabel('Log-Likelihood Difference')
plt.ylabel('Count')
plt.title('Log-Likelihood Distribution')
plt.legend()
plt.grid(True)
plt.show()



# 혼동행렬 출력
cm = confusion_matrix(test_y, y_pred, labels=['Real', 'Fake'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.grid(False)
plt.show()


# 결과 저장
with open('hize1109_test_result.txt', 'w') as f:
    for i in range(len(y_pred)):
        f.write(f"{test_file_names[i]} {y_pred[i]}\n")
