import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import pickle
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class SpeakerRecognitionSystem:

    def __init__(self, n_mfcc=13, n_components=16, sample_rate=16000):
        """
        初始化系统

        参数:
            n_mfcc: MFCC特征维数
            n_components: GMM混合成分数
            sample_rate: 采样率
        """
        self.n_mfcc = n_mfcc
        self.n_components = n_components
        self.sample_rate = sample_rate
        self.speakers = {}  # 存储说话人模型
        self.scaler = None  # 延迟初始化
        self.scaler_fitted = False

    def extract_features(self, audio_path=None, audio_data=None):

        # 加载音频
        if audio_path:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
        elif audio_data is not None:
            y = audio_data
            sr = self.sample_rate
        else:
            raise ValueError("必须提供audio_path或audio_data")

        # 预加重
        y = librosa.effects.preemphasis(y)

        # 提取MFCC特征
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_fft=512,
            hop_length=160,
            win_length=400
        )

        # 提取一阶差分
        mfcc_delta = librosa.feature.delta(mfcc)

        # 提取二阶差分
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        # 合并特征
        features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])

        # 转置使每行为一帧特征
        features = features.T

        return features

    def _init_scaler(self, features):
        #初始化并拟合scaler
        if self.scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(features)
            self.scaler_fitted = True
            print("特征标准化器已初始化")
        elif not self.scaler_fitted:
            self.scaler.fit(features)
            self.scaler_fitted = True

    def enroll_speaker(self, speaker_name, audio_path=None, audio_data=None):
        """
        注册说话人

        参数:
            speaker_name: 说话人姓名
            audio_path: 音频文件路径
            audio_data: 音频数据
        """
        print(f"正在注册说话人: {speaker_name}")

        # 提取特征
        features = self.extract_features(audio_path, audio_data)
        print(f"提取特征维度: {features.shape}")

        # 初始化或更新scaler
        if not self.scaler_fitted:
            self._init_scaler(features)
            normalized_features = self.scaler.transform(features)
        else:
            # 如果scaler已经拟合，使用现有的scaler
            normalized_features = self.scaler.transform(features)

        # 训练说话人GMM模型
        try:
            speaker_gmm = GaussianMixture(
                n_components=min(self.n_components, len(features) // 5),  # 动态调整组件数
                covariance_type='diag',
                max_iter=200,
                random_state=42,
                n_init=3
            )
            speaker_gmm.fit(normalized_features)

            # 保存说话人模型
            self.speakers[speaker_name] = {
                'model': speaker_gmm,
                'features': normalized_features,
                'enrolled_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            print(f"说话人 '{speaker_name}' 注册成功!")

        except Exception as e:
            print(f"注册失败: {e}")
            raise

    def identify_speaker(self, audio_path=None, audio_data=None, threshold=-100):
        """
        识别说话人

        参数:
            audio_path: 音频文件路径
            audio_data: 音频数据
            threshold: 识别阈值

        返回:
            result: 识别结果字典
        """
        if not self.speakers:
            return {
                'speaker': '未知',
                'confidence': 0,
                'score': float('-inf'),
                'success': False,
                'message': '没有注册的说话人'
            }

        if not self.scaler_fitted:
            return {
                'speaker': '错误',
                'confidence': 0,
                'score': float('-inf'),
                'success': False,
                'message': '系统未初始化，请先注册说话人'
            }

        # 提取特征
        features = self.extract_features(audio_path, audio_data)
        normalized_features = self.scaler.transform(features)

        # 计算每个说话人的得分
        scores = {}
        for speaker_name, speaker_data in self.speakers.items():
            model = speaker_data['model']
            # 计算对数似然
            score = model.score(normalized_features)
            scores[speaker_name] = score

        # 找到最高分
        best_speaker = max(scores, key=scores.get)
        best_score = scores[best_speaker]

        # 判断是否超过阈值
        if best_score > threshold:
            # 计算置信度（归一化）
            exp_scores = {k: np.exp(v - best_score) for k, v in scores.items()}  # 数值稳定
            total_exp = sum(exp_scores.values())
            confidence = exp_scores[best_speaker] / total_exp * 100

            return {
                'speaker': best_speaker,
                'confidence': round(confidence, 2),
                'score': round(best_score, 2),
                'success': True,
                'all_scores': {k: round(v, 2) for k, v in scores.items()}
            }
        else:
            return {
                'speaker': '未知说话人',
                'confidence': 0,
                'score': round(best_score, 2),
                'success': False,
                'all_scores': {k: round(v, 2) for k, v in scores.items()}
            }

    def verify_speaker(self, speaker_name, audio_path=None, audio_data=None, threshold=-100):
        """
        验证说话人（1:1验证）

        参数:
            speaker_name: 要验证的说话人姓名
            audio_path: 音频文件路径
            audio_data: 音频数据
            threshold: 验证阈值

        返回:
            result: 验证结果
        """
        if speaker_name not in self.speakers:
            return {
                'verified': False,
                'message': f"说话人 '{speaker_name}' 未注册"
            }

        if not self.scaler_fitted:
            return {
                'verified': False,
                'message': '系统未初始化'
            }

        # 提取特征
        features = self.extract_features(audio_path, audio_data)
        normalized_features = self.scaler.transform(features)

        # 计算得分
        model = self.speakers[speaker_name]['model']
        score = model.score(normalized_features)

        verified = score > threshold

        return {
            'verified': verified,
            'score': round(score, 2),
            'threshold': threshold,
            'message': '验证通过' if verified else '验证失败'
        }

    def record_audio(self, duration=3, filename=None):
        """
        录制音频

        参数:
            duration: 录音时长(秒)
            filename: 保存文件名

        返回:
            audio_data: 音频数据
        """
        print(f"🎤 开始录音 {duration} 秒...")
        print("请开始说话...")

        audio_data = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        print("✓ 录音完成!")

        audio_data = audio_data.flatten()

        if filename:
            sf.write(filename, audio_data, self.sample_rate)
            print(f"✓ 音频已保存到: {filename}")

        return audio_data

    def delete_speaker(self, speaker_name):
        """删除说话人"""
        if speaker_name in self.speakers:
            del self.speakers[speaker_name]
            print(f"✓ 说话人 '{speaker_name}' 已删除")
            return True
        else:
            print(f"✗ 说话人 '{speaker_name}' 不存在")
            return False

    def save_model(self, filepath='speaker_model.pkl'):
        """保存模型"""
        model_data = {
            'speakers': self.speakers,
            'scaler': self.scaler,
            'scaler_fitted': self.scaler_fitted,
            'n_mfcc': self.n_mfcc,
            'n_components': self.n_components,
            'sample_rate': self.sample_rate
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"✓ 模型已保存到: {filepath}")

    def load_model(self, filepath='speaker_model.pkl'):
        """加载模型"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)

            self.speakers = model_data['speakers']
            self.scaler = model_data['scaler']
            self.scaler_fitted = model_data.get('scaler_fitted', True)
            self.n_mfcc = model_data['n_mfcc']
            self.n_components = model_data['n_components']
            self.sample_rate = model_data['sample_rate']
            print(f"✓ 模型已从 {filepath} 加载")
            print(f"✓ 加载了 {len(self.speakers)} 个说话人")
        except Exception as e:
            print(f"✗ 加载失败: {e}")

    def list_speakers(self):
        """列出所有注册的说话人"""
        if not self.speakers:
            print("\n暂无注册的说话人")
            return

        print("\n" + "=" * 60)
        print(f"已注册的说话人 (共 {len(self.speakers)} 人)")
        print("=" * 60)
        for i, (name, data) in enumerate(self.speakers.items(), 1):
            print(f"\n{i}. 姓名: {name}")
            print(f"   注册时间: {data['enrolled_at']}")
            print(f"   特征维度: {data['features'].shape}")
        print("=" * 60)


def main():
    """主函数 - 交互式界面"""
    system = SpeakerRecognitionSystem()

    print("\n" + "=" * 60)
    print(" " * 20 + "声纹识别系统")
    print("=" * 60)
    print("\n提示: 建议录音时长 5 秒以上，说话清晰自然\n")

    while True:
        print("\n请选择操作:")
        print("  1. 注册说话人")
        print("  2. 识别说话人")
        print("  3. 验证说话人")
        print("  4. 列出所有说话人")
        print("  5. 删除说话人")
        print("  6. 保存模型")
        print("  7. 加载模型")
        print("  8. 退出")

        choice = input("\n请输入选项 (1-8): ").strip()

        if choice == '1':
            name = input("\n请输入说话人姓名: ").strip()
            if not name:
                print(" 姓名不能为空")
                continue

            if name in system.speakers:
                confirm = input(f"说话人 '{name}' 已存在，是否覆盖? (y/n): ").strip().lower()
                if confirm != 'y':
                    continue

            duration = input("录音时长(秒，建议5秒以上，默认5): ").strip()
            duration = int(duration) if duration else 5

            try:
                audio_data = system.record_audio(duration=duration)
                system.enroll_speaker(name, audio_data=audio_data)
            except Exception as e:
                print(f" 注册失败: {e}")

        elif choice == '2':
            if not system.speakers:
                print("\n 请先注册说话人")
                continue

            duration = input("\n录音时长(秒，默认5): ").strip()
            duration = int(duration) if duration else 5

            try:
                audio_data = system.record_audio(duration=duration)
                result = system.identify_speaker(audio_data=audio_data)

                print("\n" + "=" * 50)
                print("识别结果:")
                print("=" * 50)
                if result['success']:
                    print(f"✓ 识别为: {result['speaker']}")
                    print(f"  置信度: {result['confidence']}%")
                    print(f"  得分: {result['score']}")
                else:
                    print(f"✗ {result.get('message', '未能识别说话人')}")
                    print(f"  最高得分: {result['score']}")

                if 'all_scores' in result:
                    print("\n所有候选人得分:")
                    for speaker, score in sorted(result['all_scores'].items(),
                                                 key=lambda x: x[1], reverse=True):
                        print(f"  {speaker}: {score}")
                print("=" * 50)
            except Exception as e:
                print(f" 识别失败: {e}")

        elif choice == '3':
            if not system.speakers:
                print("\n 请先注册说话人")
                continue

            print("\n已注册的说话人:")
            for i, name in enumerate(system.speakers.keys(), 1):
                print(f"  {i}. {name}")

            name = input("\n请输入要验证的说话人姓名: ").strip()
            if name not in system.speakers:
                print(f" 说话人 '{name}' 不存在")
                continue

            duration = input("录音时长(秒，默认3): ").strip()
            duration = int(duration) if duration else 3

            try:
                audio_data = system.record_audio(duration=duration)
                result = system.verify_speaker(name, audio_data=audio_data)

                print("\n" + "=" * 50)
                print(f"验证结果: {result['message']}")
                print(f"得分: {result['score']}")
                print(f"阈值: {result['threshold']}")
                print("=" * 50)
            except Exception as e:
                print(f"✗ 验证失败: {e}")

        elif choice == '4':
            system.list_speakers()

        elif choice == '5':
            if not system.speakers:
                print("\n✗ 没有可删除的说话人")
                continue

            print("\n已注册的说话人:")
            for i, name in enumerate(system.speakers.keys(), 1):
                print(f"  {i}. {name}")

            name = input("\n请输入要删除的说话人姓名: ").strip()
            system.delete_speaker(name)

        elif choice == '6':
            filepath = input("\n保存路径 (默认: speaker_model.pkl): ").strip()
            filepath = filepath or 'speaker_model.pkl'
            try:
                system.save_model(filepath)
            except Exception as e:
                print(f"✗ 保存失败: {e}")

        elif choice == '7':
            filepath = input("\n加载路径 (默认: speaker_model.pkl): ").strip()
            filepath = filepath or 'speaker_model.pkl'
            if os.path.exists(filepath):
                system.load_model(filepath)
            else:
                print(f"✗ 文件不存在: {filepath}")

        elif choice == '8':
            print("\n感谢使用声纹识别系统！再见！\n")
            break

        else:
            print(" 无效选项，请重新选择")


if __name__ == "__main__":
    main()