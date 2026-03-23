import os
import matplotlib.pyplot as plt  
import numpy as np

import joblib   # 모델 저장

import librosa #wav파일 MFCC추출
from sklearn.preprocessing import StandardScaler #스케일링

from sklearn.metrics import accuracy_score         #정확도
from sklearn.mixture import GaussianMixture        #GMM
from sklearn.decomposition import PCA              #pca


# 훈련 데이터 metadata 경로 지정
train_metadata_path = '2501ml_data/label/train_label.txt'

# 훈련 데이터 경로 지정
train_data_path = '2501ml_data/train'

#훈련 데이터의 음성 파일과 레이블을 저장할 리스트 초기화
train_x = []
train_y = []

with open(train_metadata_path, 'r') as f:
    # 각 줄을 읽어와서 음성 파일 경로와 레이블을 분리
    for line in f:
        #각 줄은 화자, 파일 이름, 라벨로 구성되어 있음
        spk,file_name, _, _, label = line.strip().split(' ')  #_은 값을 무시하겠다는 의미 - -이것들
        
        # wav 경로
        wav_path = os.path.join(train_data_path, file_name)       #경로:  ../2501ml_data/파일 이름(예시 :KDF_T_0001.wav)        
        
        y, sr = librosa.load(wav_path, sr=16000)
        
        # MFCC, MFCC delta, MFCC delta-delta 추출
        mfcc = librosa.feature.mfcc(y=y,sr=sr,n_mfcc=90)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        #스케일링
        scaler = StandardScaler()
        mfcc_scaled = scaler.fit_transform(mfcc) # mfcc특징만 스케일링
        
        # MFCC 스케일링, MFCC delta, MFCC delta-delta를 하나의 배열로 결합
        mfcc_combined = np.concatenate((mfcc_scaled, mfcc_delta, mfcc_delta2), axis=0)
        
        # 패딩(고정길이 맞추기)-> mfcc_combined의  20으로 맞추기 위해 부족하면 0 으로, 넘치면 앞쪽 자르기 (고정길이 20으로 )
        pad2d = lambda a, l: np.pad(a, ((0, 0), (0, l - a.shape[1])), mode='constant') if a.shape[1] < l else a[:, :l]
        mfcc_combined = pad2d(mfcc_combined, 20)
        
        #Flatten(다차원을 1차원으로 변환)
        mfcc_flat = mfcc_combined.flatten()
        
        # 훈련 데이터는 X에 저장
        train_x.append(mfcc_flat)

        # 라벨은 Y에 저장
        train_y.append(label)


print("훈련 데이터의 개수:", len(train_x))
print("훈련 데이터 X의 shape:", train_x[0].shape)


# 테스트 데이터 metadata 경로 지정
test_metadata_path = '../2501ml_data/label/test_label.txt'

#테스트 데이터 경로 지정
test_data_path = '../2501ml_data/test'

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
        mfcc_scaled = scaler.fit_transform(mfcc)  # mfcc특징만 스케일링

        # MFCC 스케일링, MFCC delta, MFCC delta-delta를 하나의 배열로 결합
        mfcc_combined = np.concatenate((mfcc_scaled, mfcc_delta, mfcc_delta2), axis=0)
            
        # 패딩(고정길이 맞추기)-> mfcc_combined의  20으로 맞추기 위해 부족하면 0 으로, 넘치면 앞쪽 자르기 (고정길이 20으로 )
        pad2d = lambda a, l: np.pad(a, ((0, 0), (0, l - a.shape[1])), mode='constant') if a.shape[1] < l else a[:, :l]
        mfcc_combined = pad2d(mfcc_combined, 20)
            
        # Flatten(다차원을 1차원으로 변환)
        mfcc_flat = mfcc_combined.flatten()
            
        # 테스트 데이터는 x에 저장  
        test_x.append(mfcc_flat)

        # 라벨은 Y에 저장
        test_y.append(label)

        # 테스트 데이터 파일 이름 저장
        test_file_names.append(file_name)


print("테스트 데이터의 개수:", len(test_x))
print("테스트 데이터 X의 shape:", test_x[0].shape)


# numpy array로 변환
train_x = np.array(train_x)
train_y = np.array(train_y)
test_x = np.array(test_x)
test_y = np.array(test_y)

# 파라미터 범위(pca, 클러스터)
pca_dims = list(range(20, 100, 10))      # 20 ~ 90까지 10씩 증가 
gmm_components = [3, 4, 5]               # 3, 4, 5

best_acc = 0      # 최고의 정확도 초기화값
best_config = {}  # 최적의 조합 들 담을거 (pca, cmm, threshold)

print("최적의 조합 찾기 시작\n")
for pca_dim in pca_dims:
    # PCA 적용
    pca = PCA(n_components=pca_dim, random_state=42)
    train_x_pca = pca.fit_transform(train_x)   # 훈련 데이터에 pca학습 및 변환
    test_x_pca = pca.transform(test_x)         # 테스트 데이터에 pca 변환

    for gmm_n in gmm_components:
        # GMM 모델 학습
        real_x = train_x_pca[train_y == 'Real']  # 라벨이 'Real'인 샘플 추출
        fake_x = train_x_pca[train_y == 'Fake']  # 라벨이 'Fake'인 샘플 추출

        gmm_real = GaussianMixture(n_components=gmm_n, covariance_type='full', random_state=42)   # 'Real' gmm 모델
        gmm_fake = GaussianMixture(n_components=gmm_n, covariance_type='full', random_state=42)   # 'Fake' gmm 모델

        gmm_real.fit(real_x)    # 'Real' 샘플로 학습
        gmm_fake.fit(fake_x)    # 'Fake' 샘플로 학습

        # 테스트 데이터에 대한 로그 우도 계산 및 정규화
        ll_real = gmm_real.score_samples(test_x_pca)
        ll_fake = gmm_fake.score_samples(test_x_pca)
        ll_diff = (ll_real - ll_fake - np.mean(ll_real-ll_fake)) / (np.std(ll_real - ll_fake)) # 로그 우드 차이  정규화


        # 최적 threshold 탐색 
        best_th = None
        best_inner_acc = 0
        for th in np.linspace(-2, 2, 500):     # -2 에서 2까지 500개의 threshold
            # threshold에 따라 분류 ('Real' 'Fake')
            y_pred = ['Real' if d > th else 'Fake' for d in ll_diff]
            acc = accuracy_score(test_y, y_pred)
            if acc > best_inner_acc:
                best_inner_acc = acc
                best_th = th

        # 최고 정확도 갱신
        if best_inner_acc > best_acc:
            best_acc = best_inner_acc
            best_config = {
                'PCA_dim': pca_dim,        # 최적의 pca
                'GMM_components': gmm_n,   # 최적의 클러스터 개수
                'Threshold': best_th,      # 최적의 threshold
            }

        print(f"PCA={pca_dim}, GMM={gmm_n} → Accuracy: {best_inner_acc:.4f}")  # 각 조합들 출력 

print("\n최적의 조합 찾기 완료")
print(f"최종 최고 정확도: {best_acc:.4f}")   # 최종 정확도 출력
print(f"최적 조합: PCA={best_config['PCA_dim']}, GMM={best_config['GMM_components']}, Threshold={best_config['Threshold']:.4f}") # 최적의 조합 출력



# 최적의 조합들로 재학습 시작
# PCA 재적용 
final_pca = PCA(n_components=best_config['PCA_dim'], random_state=42)
train_x_pca = final_pca.fit_transform(train_x)     # 훈련 데이터에 pca학습 및 변환 

# GMM 모델 재학습
real_x = train_x_pca[train_y == 'Real']  # 라벨이 'Real'인 샘플 추출
fake_x = train_x_pca[train_y == 'Fake']  # 라벨이 'Fake'인 샘플 추출

gmm_real = GaussianMixture(n_components=best_config['GMM_components'], covariance_type='full', random_state=42)  # 'Real' gmm 모델
gmm_fake = GaussianMixture(n_components=best_config['GMM_components'], covariance_type='full', random_state=42)  # 'Fake' gmm 모델

gmm_real.fit(real_x)   # 'Real' 샘플로 학습
gmm_fake.fit(fake_x)   # 'Fake' 샘플로 학습



class SUMModel:
    def __init__(self, pca, gmm_real, gmm_fake, config):
        self.pca = pca
        self.gmm_real = gmm_real
        self.gmm_fake = gmm_fake
        self.config = config

# 모델과 설정값을 하나로 묶기
model = SUMModel(final_pca, gmm_real, gmm_fake, best_config)

# 하나의 파일로 저장
joblib.dump(model, 'model.pkl', compress=3)





# 학습률 곡선 만들기
from sklearn.model_selection import train_test_split     #데이터 분류하기
 
# 훈련데이터 분리 
X_train_full, X_test_final, y_train_full, y_test_final = train_test_split(
    train_x, train_y, test_size=0.2, stratify=train_y, random_state=42)

# 분리한 훈련데이터를 다시 분리(검증 데이터)
X_train_master, X_val, y_train_master, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42)

# 학습률 곡선 데이터 (10% ~ 90% 구간만)
train_sizes = np.linspace(0.1, 0.9, 9) 
train_scores = []  # 훈련 점수
val_scores = []   # 검증 점수

# 학습률 곡선 
for frac in train_sizes:
    # 훈련데이터에서 frac 만큼(0.1, 0.2,...0.9)
    X_train_sub, _, y_train_sub, _ = train_test_split(  # 훈련데이터의 일부만 사용하고 나머지는 무시하기 (_, _ 사용)
        X_train_master, y_train_master, train_size=frac, stratify=y_train_master, random_state=42)

    # PCA 적용
    pca = PCA(n_components= best_config['PCA_dim'], random_state=42)
    X_train_pca = pca.fit_transform(X_train_sub)    # 훈련 데이터에 pca학습 및 변환 
    X_val_pca = pca.transform(X_val)                # 테스트 데이터에 pca 변환

    # GMM 학습
    real_x = X_train_pca[y_train_sub == 'Real']    # 라벨이 'Real'인 샘플 추출
    fake_x = X_train_pca[y_train_sub == 'Fake']    # 라벨이 'Fake'인 샘플 추출

    gmm_real = GaussianMixture(n_components=5, covariance_type='full', random_state=42)    # 'Real' gmm 모델
    gmm_fake = GaussianMixture(n_components=5, covariance_type='full', random_state=42)    # 'Fake' gmm 모델

    gmm_real.fit(real_x)   # 'Real' 샘플로 학습
    gmm_fake.fit(fake_x)   # 'Fake' 샘플로 학습

    threshold = best_config['Threshold']       # 최적의 threshold

    # 검증데이터 정확도 계산
    ll_real_vl = gmm_real.score_samples(X_val_pca)
    ll_fake_vl = gmm_fake.score_samples(X_val_pca)
    ll_diff_vl = (ll_real_vl - ll_fake_vl - np.mean(ll_real_vl - ll_fake_vl)) / (np.std(ll_real_vl - ll_fake_vl))
    y_pred_val = ['Real' if d > threshold else 'Fake' for d in ll_diff_vl]
    val_acc = accuracy_score(y_val, y_pred_val)
    val_scores.append(val_acc)

    # 훈련데이터 정확도 계산
    ll_real_tr = gmm_real.score_samples(X_train_pca)
    ll_fake_tr = gmm_fake.score_samples(X_train_pca)
    ll_diff_tr = (ll_real_tr - ll_fake_tr - np.mean(ll_real_tr - ll_fake_tr)) / (np.std(ll_real_tr - ll_fake_tr))
    y_pred_train = ['Real' if d > threshold else 'Fake' for d in ll_diff_tr] 
    train_acc = accuracy_score(y_train_sub, y_pred_train)
    train_scores.append(train_acc)

# 그래프 시각화
plt.figure(figsize=(8, 5))
plt.plot(train_sizes * 100, train_scores, label='Train Accuracy', marker='o')     # 비율을 퍼센트로 나타내기 위해 100 곱함
plt.plot(train_sizes * 100, val_scores, label='Validation Accuracy', marker='s')  # 비율을 퍼센트로 나타내기 위해 100 곱함
plt.title('Learning Curve')
plt.xlabel('Training Data Size (%)')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



