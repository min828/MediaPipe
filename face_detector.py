#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp

# =========================================
# 🧩 Mediapipe 초기화 (Face Mesh)
# =========================================
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# FaceMesh 객체 생성 (얼굴 랜드마크 감지용)
face_mesh = mp_face_mesh.FaceMesh(
    # static_image_mode=False,     # 동영상 입력
    static_image_mode=False,       # 동영상 입력 (False로 설정하여 추적 최적화)
    max_num_faces=1,               # 최대 얼굴 개수
    refine_landmarks=True,         # 눈, 입술 주변 랜드마크 정교화
    min_detection_confidence=0.5,  # 탐지 신뢰도
    min_tracking_confidence=0.5    # 추적 신뢰도
)

# =========================================
# 📸 카메라 연결
# =========================================
cap = cv2.VideoCapture(0)            # 기본 카메라 사용시
# cap = cv2.VideoCapture("face.mp4") # 동영상 파일 사용 시 (파일 이름에 맞게 변경하세요)

print("📷 카메라 스트림 시작 — ESC를 눌러 종료합니다.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("⚠️ 프레임을 읽지 못했습니다. 카메라 연결 또는 동영상 파일을 확인하세요.")
        break

    # 좌우 반전 (셀카 뷰)
    image = cv2.flip(image, 1)

    # BGR → RGB 변환 (MediaPipe 처리를 위해)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 얼굴 메쉬 감지 수행
    # MediaPipe는 처리 후 결과를 포함하는 객체를 반환하며, 이미지 자체를 수정하지 않습니다.
    result = face_mesh.process(image_rgb)

    # 🧑 랜드마크 및 메쉬 표시
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            # 1. 얼굴 외곽선 (Contours) 그리기
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS, # 얼굴 윤곽선 연결 사용
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_contours_style())
            
            # 2. 눈과 홍채 (Irises) 그리기 (정교화된 랜드마크를 사용해야 합니다)
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES, # 눈과 홍채 연결 사용
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_iris_connections_style())

            # 참고: 전체 메쉬 (FACEMESH_TESSELATION)를 그리려면 위의 CONTOURS 대신 사용하거나 추가할 수 있습니다.
            # 하지만 너무 복잡해 보일 수 있습니다.
            
    # 화면 표시
    cv2.imshow('🧑 MediaPipe Face Mesh Detector', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()