#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp
import yt_dlp # yt-dlp 라이브러리 필요

# =========================================
# ⚙️ 유튜브 스트림 URL 추출 함수
# =========================================
def get_youtube_stream(youtube_url):
    """
    YouTube 링크로부터 OpenCV가 재생 가능한 스트림 URL을 추출합니다.
    """
    ydl_opts = {
        'format': 'best[ext=mp4]/best', # mp4 파일 우선 선택
        'noplaylist': True,             # 재생 목록 파일 생성 방지
        'quiet': True,                  # 콘솔 출력 최소화
        'no_warnings': True,            # 경고 메시지 숨기기
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            # 가장 좋은 mp4 포맷의 URL 반환
            return info['url']
    except Exception as e:
        print(f"yt-dlp 오류 발생: {e}")
        return None

# =========================================
# ⏯️ 유튜브 영상 URL
# =========================================
# 원하는 유튜브 쇼츠 URL로 변경하세요.
youtube_url = "https://youtube.com/shorts/PWGWHPTTJ80?si=gRN8B1BjVBhosU5E"

print(f"📺 유튜브 스트림 URL을 가져오는 중...")
video_stream_url = get_youtube_stream(youtube_url)

if video_stream_url is None:
    print("❌ 유튜브 스트림 URL을 가져오는데 실패했습니다. 프로그램을 종료합니다.")
    exit()

# =========================================
# 🧩 Mediapipe 초기화
# =========================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,       # 동영상 입력
    max_num_hands=2,               # 최대 손 개수
    min_detection_confidence=0.5,  # 탐지 신뢰도
    min_tracking_confidence=0.5    # 추적 신뢰도
)

# =========================================
# 🎥 유튜브 영상 열기
# =========================================
cap = cv2.VideoCapture(video_stream_url)

if not cap.isOpened():
    print("❌ 유튜브 영상을 열 수 없습니다. URL 또는 네트워크 연결을 확인하세요.")
    exit()

print("🎬 유튜브 스트림 재생 시작 - ESC를 눌러 종료합니다.")

# =========================================
# 🖐️ 실시간 손 감지 루프
# =========================================
while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("⚠️ 영상이 끝났거나 프레임을 읽지 못했습니다.")
        break

    # image = cv2.resize(image, (960, 540)) # 필요시 화면 크기 조정

    # 좌우 반전 (원본 영상에는 필요 없을 수 있음)
    # image = cv2.flip(image, 1)

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 손 감지 수행
    result = hands.process(image_rgb)

    # 🖐️ 손 랜드마크 표시
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

    # 화면 표시
    cv2.imshow('🖐️ MediaPipe Hand Detector (Youtube)', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()