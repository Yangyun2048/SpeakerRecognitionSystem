import os

from speaker_recognition import SpeakerRecognitionSystem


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