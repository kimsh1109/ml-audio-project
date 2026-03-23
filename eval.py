import os
import matplotlib.pyplot as plt
import numpy as np

import joblib

import librosa #wav파일 MFCC추출
from sklearn.preprocessing import StandardScaler #스케일링
from sklearn.decomposition import PCA              #pca


# 테스트 데이터 metadata 경로 지정
eval_metadata_path = 'data_eval_B/label/eval_label.txt'

#테스트 데이터 경로 지정
eval_data_path = 'data_eval_B/eval'

#테스트 데이터의 음성 파일과 레이블을 저장할 리스트 초기화
eval_file_names = []
eval_x = []

with open(eval_metadata_path, 'r') as f:
    #각 줄을 읽어와서 음성 파일 경로와 레이블을 분리
    for line in f:
        # 각 줄은 화자, 파일 이름, 라벨로 구성되어 있음
        spk, file_name, _, _,_ = line.strip().split(' ')
        #parts = line.strip().split()

        #spk = parts[0]
        #file_name = parts[1]
        
        # wav 경로
        wav_path = os.path.join(eval_data_path, file_name)
        
        y, sr = librosa.load(wav_path, sr=16000)
         
        # MFCC, MFCC delta, MFCC delta-delta 추출
        mfcc = librosa.feature.mfcc(y=y,sr=sr,n_mfcc=90)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        # 스케일링
        scaler = StandardScaler()
        mfcc_scaled = scaler.fit_transform(mfcc)

        # MFCC 스케일링, MFCC delta, MFCC delta-delta를 하나의 배열로 결합
        mfcc_combined = np.concatenate((mfcc_scaled, mfcc_delta, mfcc_delta2), axis=0)
        
        # 패딩(고정길이 맞추기)
        pad2d = lambda a, l: np.pad(a, ((0, 0), (0, l - a.shape[1])), mode='constant') if a.shape[1] < l else a[:, :l]
        mfcc_combined = pad2d(mfcc_combined, 20)
        
        # Flatten
        mfcc_flat = mfcc_combined.flatten()
        
        # 테스트 데이터는 x에 저장  
        eval_x.append(mfcc_flat)

        # 테스트 데이터 파일 이름 저장
        eval_file_names.append(file_name)


eval_x = np.array(eval_x)

# 모델 로드
class SUMModel:
    def __init__(self, pca, gmm_real, gmm_fake, config):
        self.pca = pca
        self.gmm_real = gmm_real
        self.gmm_fake = gmm_fake
        self.config = config
model = joblib.load('model.pkl')



#pca적용
eval_x_pca=model.pca.transform(eval_x)

#gmm 확률 점수 계산
ll_real = model.gmm_real.score_samples(eval_x_pca)
ll_fake = model.gmm_fake.score_samples(eval_x_pca)

# 확률 차이 및 정규화
ll_diff = (ll_real - ll_fake - np.mean(ll_real - ll_fake)) / (np.std(ll_real - ll_fake))

y_pred = ['Real' if d > model.config['Threshold'] else 'Fake' for d in ll_diff]


# 결과 저장 (팀명_eval_result.txt)
with open('hize1109_eval_result.txt', 'w') as f:
    for i in range(len(y_pred)):
        f.write(f"{eval_file_names[i]} {y_pred[i]}\n")