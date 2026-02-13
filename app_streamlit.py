import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from math import sqrt, atan2, degrees
import os
import tempfile


# ═══════════════════════════════════════════════════════════
#   ANALISI COMPLETA ULTRA PRECISA VISO FRONTALE + LATERALE
#   100+ MISURAZIONI DI BELLEZZA GOLDEN RATIO
# ═══════════════════════════════════════════════════════════

# Inizializza MediaPipe Face Mesh (468 landmark)
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# Funzioni utilità globali
def dist(p1, p2):
    """Distanza euclidea tra due punti 2D"""
    return sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def dist3d(p1, p2):
    """Distanza euclidea tra due punti 3D"""
    return sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

def angle_3p(p1, p2, p3):
    """Angolo in gradi tra 3 punti (p2 è vertice)"""
    ang = degrees(atan2(p3[1]-p2[1], p3[0]-p2[0]) - atan2(p1[1]-p2[1], p1[0]-p2[0]))
    return abs(ang)

def midpoint(p1, p2):
    """Punto medio tra due punti"""
    return ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)

def line_angle(p1, p2):
    """Angolo di inclinazione di una linea in gradi"""
    return degrees(atan2(p2[1]-p1[1], p2[0]-p1[0]))

def analyze_image(img_path, view_type="FRONTALE"):    
    print(f"\n[DEBUG] analyze_image chiamata con: path='{img_path}', view_type='{view_type}'")

    print(f"\n[DEBUG] Chiamata analyze_image: path='{img_path}', view_type='{view_type}'")

    """
    Analizza una singola immagine (frontale o laterale)
    Restituisce dizionario completo con TUTTE le misure
    """
    if not os.path.exists(img_path):
        print(f"⚠️  File {img_path} non trovato, skip...")
        return None
    
    image = cv2.imread(img_path)
    if image is None:
        print(f"❌ Errore lettura {img_path}")
        return None
        print(f"[DEBUG] File trovato e letto correttamente: {img_path}")

    
    h, w = image.shape[:2]
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Rileva landmark
    results = face_mesh.process(rgb_image)
    if not results.multi_face_landmarks:
        print(f"❌ Viso non rilevato in {img_path}")
        return None
    print(f"[DEBUG] Viso rilevato in {img_path}, procedo con estrazione landmark")

    
    landmarks = results.multi_face_landmarks[0].landmark
    
    # Converti in coordinate pixel 2D
    points = {}
    points_3d = {}
    for idx, lm in enumerate(landmarks):
        points[idx] = (int(lm.x * w), int(lm.y * h))
        points_3d[idx] = (lm.x * w, lm.y * h, lm.z * w)  # z in scala
    
    print(f"✓ {view_type}: Rilevati {len(points)} landmark")
    if view_type == "LATERALE":
        print("DEBUG: analisi laterale OK, procedo a salvare viso_laterale_punti.jpg")

    
    # ═══════════════════════════════════════════════════════════
    # LANDMARK CHIAVE (indici MediaPipe standard 468)
    # ═══════════════════════════════════════════════════════════
    
    # Viso generale
    chin = points[152]
    forehead_center = points[10]
    forehead_left = points[151]
    forehead_right = points[381]
    left_temple = points[234]
    right_temple = points[454]
    
    # Occhi
    left_eye_left = points[33]
    left_eye_right = points[133]
    left_eye_top = points[159]
    left_eye_bottom = points[145]
    left_eye_center = points[468] if 468 in points else midpoint(left_eye_left, left_eye_right)
    left_pupil = midpoint(left_eye_left, left_eye_right)
    
    right_eye_left = points[362]
    right_eye_right = points[263]
    right_eye_top = points[386]
    right_eye_bottom = points[374]
    right_eye_center = points[473] if 473 in points else midpoint(right_eye_left, right_eye_right)
    right_pupil = midpoint(right_eye_left, right_eye_right)
    
    # Sopracciglia
    left_brow_inner = points[107]
    left_brow_outer = points[66]
    left_brow_peak = points[105]
    right_brow_inner = points[336]
    right_brow_outer = points[296]
    right_brow_peak = points[334]
    
    # Naso
    nose_bridge_top = points[6]
    nose_bridge_mid = points[168]
    nose_tip = points[4]
    nose_left_wing = points[98]
    nose_right_wing = points[327]
    nose_bottom = points[2]
    nose_left_nostril = points[219]
    nose_right_nostril = points[439]
    
    # Bocca
    mouth_left = points[61]
    mouth_right = points[291]
    upper_lip_top = points[0]
    lower_lip_bottom = points[17]
    upper_lip_center = points[13]
    lower_lip_center = points[14]
    mouth_center = midpoint(mouth_left, mouth_right)
    
    # Zigomi e mascella
    left_cheek = points[205]
    right_cheek = points[425]
    left_cheekbone = points[116]
    right_cheekbone = points[345]
    left_jaw = points[172]
    right_jaw = points[397]
    left_jaw_angle = points[136]
    right_jaw_angle = points[365]
    
    # ═══════════════════════════════════════════════════════════
    # CALCOLI COMPLETI (100+ MISURE)
    # ═══════════════════════════════════════════════════════════
    
    golden = 1.618
    
    # ━━━ 1. DIMENSIONI GENERALI VISO ━━━
    face_height = dist(forehead_center, chin)
    face_width_eyes = dist(left_eye_left, right_eye_right)
    face_width_cheeks = dist(left_cheek, right_cheek)
    face_width_cheekbones = dist(left_cheekbone, right_cheekbone)
    face_width_temples = dist(left_temple, right_temple)
    face_width_jaw = dist(left_jaw, right_jaw)
    face_width_forehead = dist(forehead_left, forehead_right)
    
    # ━━━ 2. THIRDS RULE (terzi verticali) ━━━
    third_1 = dist(forehead_center, nose_bridge_top)  # Fronte
    third_2 = dist(nose_bridge_top, nose_bottom)      # Medio
    third_3 = dist(nose_bottom, chin)                 # Inferiore
    thirds_ratio_1_2 = third_1 / third_2 if third_2 > 0 else 0
    thirds_ratio_2_3 = third_2 / third_3 if third_3 > 0 else 0
    thirds_balance = abs(thirds_ratio_1_2 - 1.0) + abs(thirds_ratio_2_3 - 1.0)
    
    # ━━━ 3. GOLDEN RATIO VISO ━━━
    golden_ratio_face = face_height / face_width_cheeks if face_width_cheeks > 0 else 0
    deviation_golden_face = abs(golden_ratio_face - golden)
    
    # ━━━ 4. NUOVI RAPPORTI LARGHEZZA ━━━
    forehead_to_cheeks = face_width_forehead / face_width_cheeks if face_width_cheeks > 0 else 0
    temples_to_cheeks = face_width_temples / face_width_cheeks if face_width_cheeks > 0 else 0
    jaw_to_cheeks = face_width_jaw / face_width_cheeks if face_width_cheeks > 0 else 0
    jaw_to_temples = face_width_jaw / face_width_temples if face_width_temples > 0 else 0
    cheekbones_to_cheeks = face_width_cheekbones / face_width_cheeks if face_width_cheeks > 0 else 0
    
    # ━━━ 5. PROPORZIONI VERTICALI FRONTE ━━━
    forehead_height = dist(forehead_center, nose_bridge_top)
    forehead_to_face = forehead_height / face_height if face_height > 0 else 0
    
    # Linea capelli stimata (landmark 10 è approssimato)
    hairline_to_brow = dist(forehead_center, left_brow_peak)
    brow_to_nose = dist(left_brow_peak, nose_bridge_top)
    hairline_brow_ratio = hairline_to_brow / brow_to_nose if brow_to_nose > 0 else 0
    
    # ━━━ 6. OCCHI ━━━
    eye_left_width = dist(left_eye_left, left_eye_right)
    eye_left_height = dist(left_eye_top, left_eye_bottom)
    eye_right_width = dist(right_eye_left, right_eye_right)
    eye_right_height = dist(right_eye_top, right_eye_bottom)
    
    eye_left_ratio = eye_left_width / eye_left_height if eye_left_height > 0 else 0
    eye_right_ratio = eye_right_width / eye_right_height if eye_right_height > 0 else 0
    
    interocular_distance = dist(left_pupil, right_pupil)
    interocular_to_face = interocular_distance / face_width_cheeks if face_width_cheeks > 0 else 0
    
    # Distanza occhio-tempia
    eye_to_temple_left = dist(left_eye_left, left_temple)
    eye_to_temple_right = dist(right_eye_right, right_temple)
    
    # ━━━ 7. SOPRACCIGLIA ━━━
    brow_left_length = dist(left_brow_inner, left_brow_outer)
    brow_right_length = dist(right_brow_inner, right_brow_outer)
    brow_distance = dist(left_brow_inner, right_brow_inner)
    brow_to_eye_left = dist(left_brow_peak, left_eye_top)
    brow_to_eye_right = dist(right_brow_peak, right_eye_top)
    
    # ━━━ 8. NASO ━━━
    nose_length = dist(nose_bridge_top, nose_tip)
    nose_width = dist(nose_left_wing, nose_right_wing)
    nose_ratio = nose_length / nose_width if nose_width > 0 else 0
    nose_width_to_face = nose_width / face_width_cheeks if face_width_cheeks > 0 else 0
    nose_to_interocular = nose_width / interocular_distance if interocular_distance > 0 else 0
    
    nostril_width = dist(nose_left_nostril, nose_right_nostril)
    nose_bridge_length = dist(nose_bridge_top, nose_bridge_mid)
    
    # ━━━ 9. BOCCA E LABBRA ━━━
    mouth_width = dist(mouth_left, mouth_right)
    mouth_height = dist(upper_lip_top, lower_lip_bottom)
    mouth_ratio = mouth_width / mouth_height if mouth_height > 0 else 0
    mouth_to_face = mouth_width / face_width_cheeks if face_width_cheeks > 0 else 0
    mouth_to_interocular = mouth_width / interocular_distance if interocular_distance > 0 else 0
    
    upper_lip_height = dist(upper_lip_top, upper_lip_center)
    lower_lip_height = dist(lower_lip_center, lower_lip_bottom)
    lip_ratio = lower_lip_height / upper_lip_height if upper_lip_height > 0 else 0
    
    # ━━━ 10. PROPORZIONI PUPILLA-BOCCA-MENTO ━━━
    pupil_center = midpoint(left_pupil, right_pupil)
    pupil_to_mouth = dist(pupil_center, mouth_center)
    pupil_to_chin = dist(pupil_center, chin)
    pupil_mouth_chin = pupil_to_mouth / pupil_to_chin if pupil_to_chin > 0 else 0
    
    eyes_to_mouth = dist(pupil_center, mouth_center)
    eyes_to_chin = dist(pupil_center, chin)
    nose_to_chin = dist(nose_tip, chin)
    
    # Occhi-bocca rispetto terzo medio
    eyes_mouth_third = eyes_to_mouth / third_2 if third_2 > 0 else 0
    
    # ━━━ 11. ZIGOMI E MASCELLA ━━━
    cheek_width = dist(left_cheek, right_cheek)
    jaw_width = dist(left_jaw, right_jaw)
    cheek_to_jaw_ratio = cheek_width / jaw_width if jaw_width > 0 else 0
    
    # Angoli mascella
    angle_jaw_left = angle_3p(left_temple, left_cheek, left_jaw)
    angle_jaw_right = angle_3p(right_temple, right_cheek, right_jaw)
    
    # Altezza zigomi
    cheekbone_height_left = abs(left_cheekbone[1] - chin[1])
    cheekbone_height_right = abs(right_cheekbone[1] - chin[1])
    
    # ━━━ 12. CANTING (inclinazioni linee) ━━━
    eye_line_angle = line_angle(left_eye_left, right_eye_right)
    mouth_line_angle = line_angle(mouth_left, mouth_right)
    jaw_line_angle = line_angle(left_jaw, right_jaw)
    
    # Canting rispetto orizzontale (ideale = 0)
    eye_canting = abs(eye_line_angle)
    mouth_canting = abs(mouth_line_angle)
    
    # ━━━ 13. SIMMETRIA (confronto lati sinistro/destro) ━━━
    symmetry_eyes = abs(eye_left_width - eye_right_width) / max(eye_left_width, eye_right_width) if max(eye_left_width, eye_right_width) > 0 else 0
    symmetry_brows = abs(brow_left_length - brow_right_length) / max(brow_left_length, brow_right_length) if max(brow_left_length, brow_right_length) > 0 else 0
    symmetry_cheeks_x = abs(abs(left_cheek[0] - w//2) - abs(right_cheek[0] - w//2)) / face_width_cheeks if face_width_cheeks > 0 else 0
    symmetry_jaw_x = abs(abs(left_jaw[0] - w//2) - abs(right_jaw[0] - w//2)) / face_width_jaw if face_width_jaw > 0 else 0
    
    symmetry_score_total = (symmetry_eyes + symmetry_brows + symmetry_cheeks_x + symmetry_jaw_x) / 4
    
    # SIMMETRIA SEPARATA SUPERIORE/INFERIORE
    symmetry_upper = (symmetry_eyes + symmetry_brows) / 2
    symmetry_lower = (symmetry_cheeks_x + symmetry_jaw_x) / 2
    
    # Simmetria verticale distanze
    left_eye_to_mouth = dist(left_eye_center, mouth_center)
    right_eye_to_mouth = dist(right_eye_center, mouth_center)
    symmetry_vertical = abs(left_eye_to_mouth - right_eye_to_mouth) / max(left_eye_to_mouth, right_eye_to_mouth) if max(left_eye_to_mouth, right_eye_to_mouth) > 0 else 0
    
    # ━━━ 14. FORMA VISO ━━━
    face_shape_ratio = face_width_cheeks / face_height if face_height > 0 else 0
    if face_shape_ratio < 0.75:
        face_shape = "Ovale allungato"
    elif face_shape_ratio < 0.85:
        face_shape = "Ovale"
    elif face_shape_ratio < 0.95:
        face_shape = "Rettangolare"
    else:
        face_shape = "Quadrato/Rotondo"
    
    # ━━━ 15. PROFILO 3D (se laterale o frontale con depth) ━━━
    profile_data = {}
    if view_type == "LATERALE":
                # Angolo profilo naso-labbra-mento
        upper_lip_3d = points_3d[0]
        profile_angle = angle_3p((nose_3d[0], nose_3d[1]), (upper_lip_3d[0], upper_lip_3d[1]), (chin_3d[0], chin_3d[1]))

        # Usa coordinata Z per profondità
        nose_3d = points_3d[1]
        chin_3d = points_3d[152]
        forehead_3d = points_3d[10]
        
        nose_projection = nose_3d[2]
        chin_projection = chin_3d[2]
        forehead_projection = forehead_3d[2]
        
        profile_nose_chin = abs(nose_projection - chin_projection)
        profile_convexity = nose_projection - chin_projection
        
        # Angolo profilo naso-labbra-mento
        upper_lip_3d = points_3d[0]
        profile_angle = angle_3p((nose_3d[0], nose_3d[1]), (upper_lip_3d[0], upper_lip_3d[1]), (chin_3d[0], chin_3d[1]))
                # --- PROFILO AVANZATO LATERALE ---
        lower_lip_3d = points_3d[17]
        nose_bridge_top_3d = points_3d[6]
        nose_bridge_mid_3d = points_3d[168]

        # Angoli naso-frontale e naso-labiale in 2D
        nasofrontal_angle = angle_3p(forehead_center, nose_bridge_top, nose_tip)
        nasolabial_angle = angle_3p(nose_tip, nose_bottom, upper_lip_center)

        # Angolo cervico-mentale approssimato (mento-collo)
        throat_point = points[200]
        cervico_mental_angle = angle_3p(lower_lip_center, chin, throat_point)

        # Proiezione 3D di maxilla, mandibola e midface
        maxilla_projection = upper_lip_3d[2]
        mandible_projection = chin_3d[2]
        midface_projection = nose_bridge_mid_3d[2]

        chin_vs_maxilla = mandible_projection - maxilla_projection
        midface_vs_forehead = midface_projection - forehead_projection

        if chin_vs_maxilla > 0.02:
            skeletal_class = "Classe III (mandibola più avanzata)"
        elif chin_vs_maxilla < -0.02:
            skeletal_class = "Classe II (mandibola più arretrata)"
        else:
            skeletal_class = "Classe I (bilanciata)"

        # Distanza labbra dalla E-line (Ricketts) naso-mento
        def point_to_line_signed(p, a, b):
            ax, ay = a
            bx, by = b
            px, py = p
            num = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            den = sqrt((bx - ax)**2 + (by - ay)**2) or 1.0
            return num / den

        e_line_start = nose_tip
        e_line_end = chin
        upper_lip_to_eline = point_to_line_signed(upper_lip_center, e_line_start, e_line_end)
        lower_lip_to_eline = point_to_line_signed(lower_lip_center, e_line_start, e_line_end)

        profile_data = {
            'nose_projection': nose_projection,
            'chin_projection': chin_projection,
            'forehead_projection': forehead_projection,
            'profile_convexity': profile_convexity,
            'profile_nose_chin_ratio': profile_nose_chin / max(abs(nose_projection), abs(chin_projection), 1),
            'profile_angle': profile_angle
        }
                # Dati avanzati di profilo
        profile_data['maxilla_projection'] = maxilla_projection
        profile_data['mandible_projection'] = mandible_projection
        profile_data['midface_projection'] = midface_projection
        profile_data['chin_vs_maxilla'] = chin_vs_maxilla
        profile_data['midface_vs_forehead'] = midface_vs_forehead
        profile_data['skeletal_class'] = skeletal_class
        profile_data['nasofrontal_angle'] = nasofrontal_angle
        profile_data['nasolabial_angle'] = nasolabial_angle
        profile_data['cervico_mental_angle'] = cervico_mental_angle
        profile_data['upper_lip_to_eline'] = upper_lip_to_eline
        profile_data['lower_lip_to_eline'] = lower_lip_to_eline

    
    # ━━━ 16. PROPORZIONI AGGIUNTIVE ━━━
    # Distanze occhi-naso
    eyes_to_nose_ratio = dist(pupil_center, nose_tip) / nose_length if nose_length > 0 else 0
    
    # Rapporto bocca-mento / naso-mento
    mouth_to_chin = dist(mouth_center, chin)
    mouth_nose_chin = mouth_to_chin / nose_to_chin if nose_to_chin > 0 else 0
    
    # Larghezza viso superiore vs inferiore
    upper_width = face_width_temples
    lower_width = face_width_jaw
    upper_lower_ratio = upper_width / lower_width if lower_width > 0 else 0
    
    # ═══════════════════════════════════════════════════════════
    # SALVA IMMAGINE ANNOTATA
    # ═══════════════════════════════════════════════════════════
    annotated = image.copy()
    mp_drawing.draw_landmarks(
        annotated,
        results.multi_face_landmarks[0],
        mp_face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1)
    )
    output_name = f'viso_{view_type.lower()}_punti.jpg'
    cv2.imwrite(output_name, annotated)
    print(f"  ✓ Salvata: {output_name}")
    if view_type == "LATERALE":
        print("[DEBUG] Immagine laterale salvata come:", output_name)


    
    # ═══════════════════════════════════════════════════════════
    # RETURN DIZIONARIO COMPLETO
    # ═══════════════════════════════════════════════════════════
    return {
        'view': view_type,
        'resolution': f"{w}x{h}",
        'image_path': img_path,
        
        # Dimensioni base
        'face_height': face_height,
        'face_width_cheeks': face_width_cheeks,
        'face_width_forehead': face_width_forehead,
        'face_width_temples': face_width_temples,
        'face_width_jaw': face_width_jaw,
        'face_width_cheekbones': face_width_cheekbones,
        'face_width_eyes': face_width_eyes,
        
        # Thirds rule
        'third_1': third_1,
        'third_2': third_2,
        'third_3': third_3,
        'thirds_ratio_1_2': thirds_ratio_1_2,
        'thirds_ratio_2_3': thirds_ratio_2_3,
        'thirds_balance': thirds_balance,
        
        # Golden ratio
        'golden_ratio_face': golden_ratio_face,
        'deviation_golden_face': deviation_golden_face,
        
        # Rapporti larghezza
        'forehead_to_cheeks': forehead_to_cheeks,
        'temples_to_cheeks': temples_to_cheeks,
        'jaw_to_cheeks': jaw_to_cheeks,
        'jaw_to_temples': jaw_to_temples,
        'cheekbones_to_cheeks': cheekbones_to_cheeks,
        
        # Proporzioni verticali
        'forehead_to_face': forehead_to_face,
        'hairline_brow_ratio': hairline_brow_ratio,
        
        # Occhi
        'eye_left_width': eye_left_width,
        'eye_left_height': eye_left_height,
        'eye_right_width': eye_right_width,
        'eye_right_height': eye_right_height,
        'eye_left_ratio': eye_left_ratio,
        'eye_right_ratio': eye_right_ratio,
        'interocular_distance': interocular_distance,
        'interocular_to_face': interocular_to_face,
        'eye_to_temple_left': eye_to_temple_left,
        'eye_to_temple_right': eye_to_temple_right,
        
        # Sopracciglia
        'brow_left_length': brow_left_length,
        'brow_right_length': brow_right_length,
        'brow_distance': brow_distance,
        'brow_to_eye_left': brow_to_eye_left,
        'brow_to_eye_right': brow_to_eye_right,
        
        # Naso
        'nose_length': nose_length,
        'nose_width': nose_width,
        'nose_ratio': nose_ratio,
        'nose_width_to_face': nose_width_to_face,
        'nose_to_interocular': nose_to_interocular,
        'nostril_width': nostril_width,
        
        # Bocca
        'mouth_width': mouth_width,
        'mouth_height': mouth_height,
        'mouth_ratio': mouth_ratio,
        'mouth_to_face': mouth_to_face,
        'mouth_to_interocular': mouth_to_interocular,
        'upper_lip_height': upper_lip_height,
        'lower_lip_height': lower_lip_height,
        'lip_ratio': lip_ratio,
        
        # Proporzioni pupilla-bocca-mento
        'pupil_to_mouth': pupil_to_mouth,
        'pupil_to_chin': pupil_to_chin,
        'pupil_mouth_chin': pupil_mouth_chin,
        'eyes_to_mouth': eyes_to_mouth,
        'eyes_to_chin': eyes_to_chin,
        'nose_to_chin': nose_to_chin,
        'eyes_mouth_third': eyes_mouth_third,
        'eyes_to_nose_ratio': eyes_to_nose_ratio,
        'mouth_nose_chin': mouth_nose_chin,
        
        # Zigomi mascella
        'cheek_width': cheek_width,
        'jaw_width': jaw_width,
        'cheek_to_jaw_ratio': cheek_to_jaw_ratio,
        'angle_jaw_left': angle_jaw_left,
        'angle_jaw_right': angle_jaw_right,
        'cheekbone_height_left': cheekbone_height_left,
        'cheekbone_height_right': cheekbone_height_right,
        
        # Canting
        'eye_line_angle': eye_line_angle,
        'mouth_line_angle': mouth_line_angle,
        'jaw_line_angle': jaw_line_angle,
        'eye_canting': eye_canting,
        'mouth_canting': mouth_canting,
        
        # Simmetria
        'symmetry_eyes': symmetry_eyes,
        'symmetry_brows': symmetry_brows,
        'symmetry_cheeks_x': symmetry_cheeks_x,
        'symmetry_jaw_x': symmetry_jaw_x,
        'symmetry_score_total': symmetry_score_total,
        'symmetry_upper': symmetry_upper,
        'symmetry_lower': symmetry_lower,
        'symmetry_vertical': symmetry_vertical,
        
        # Forma viso
        'face_shape_ratio': face_shape_ratio,
        'face_shape': face_shape,
        'upper_lower_ratio': upper_lower_ratio,
        
        # Profilo (se laterale)
        'profile': profile_data
    }


# ═══════════════════════════════════════════════════════════
# MAIN: ANALIZZA FRONTALE + LATERALE
# ═══════════════════════════════════════════════════════════

print("═" * 60)
print("  ANALISI COMPLETA ULTRA PRECISA VISO")
print("  100+ MISURAZIONI GOLDEN RATIO + PROPORZIONI")
print("═" * 60)

frontal_data = analyze_image('viso_frontale.jpg', "FRONTALE")
lateral_data = analyze_image('viso_laterale.jpg', "LATERALE")

if not frontal_data:
    print("\n❌ ERRORE: viso_frontale.jpg obbligatoria!")
    print("Rinomina la tua foto in 'viso_frontale.jpg' e rilancia.")
    exit()

# ═══════════════════════════════════════════════════════════
# GENERA REPORT COMPLETO ULTRA DETTAGLIATO
# ═══════════════════════════════════════════════════════════

golden = 1.618
d = frontal_data  # Alias breve

report = f"""
═══════════════════════════════════════════════════════════
         ANALISI COMPLETA ULTRA PRECISA PROPORZIONI FACCIALI
         Immagine Frontale: {d['image_path']}
         Risoluzione: {d['resolution']}
         {" + PROFILO LATERALE INCLUSO" if lateral_data else ""}
═══════════════════════════════════════════════════════════


【1】 DIMENSIONI GENERALI VISO (FRONTALE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Altezza viso (fronte-mento):            {d['face_height']:.1f} px
Larghezza zigomi:                       {d['face_width_cheeks']:.1f} px
Larghezza ossa zigomatiche:             {d['face_width_cheekbones']:.1f} px
Larghezza fronte:                       {d['face_width_forehead']:.1f} px
Larghezza tempie:                       {d['face_width_temples']:.1f} px
Larghezza mascella:                     {d['face_width_jaw']:.1f} px
Larghezza occhi (outer-outer):          {d['face_width_eyes']:.1f} px


【2】 GOLDEN RATIO VISO (ideale φ ≈ 1.618)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Rapporto altezza/zigomi:                {d['golden_ratio_face']:.3f}
Ideale:                                 {golden:.3f}
Deviazione:                             {d['deviation_golden_face']:.3f}
Valutazione:                            {'✓✓✓ ECCELLENTE' if d['deviation_golden_face'] < 0.05 else '✓✓ BUONO' if d['deviation_golden_face'] < 0.15 else '✓ MEDIO' if d['deviation_golden_face'] < 0.3 else '✗ BASSO'}


【3】 THIRDS RULE (terzi verticali - ideale 1:1:1)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Terzo superiore (fronte):               {d['third_1']:.1f} px
Terzo medio (occhi-naso):               {d['third_2']:.1f} px
Terzo inferiore (naso-mento):           {d['third_3']:.1f} px
Rapporto superiore/medio:               {d['thirds_ratio_1_2']:.3f} (ideale ~1.0)
Rapporto medio/inferiore:               {d['thirds_ratio_2_3']:.3f} (ideale ~1.0)
Bilanciamento totale:                   {d['thirds_balance']:.3f} (più basso meglio)
Valutazione:                            {'✓✓✓ ARMONICO' if d['thirds_balance'] < 0.20 else '✓✓ DISCRETO' if d['thirds_balance'] < 0.35 else '✓ ACCETTABILE' if d['thirds_balance'] < 0.50 else '✗ SBILANCIATO'}


【4】 RAPPORTI LARGHEZZA (ANALISI FORMA VISO)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Fronte / Zigomi:                        {d['forehead_to_cheeks']:.3f} (ideale 0.95-1.05)
Tempie / Zigomi:                        {d['temples_to_cheeks']:.3f} (ideale 0.85-0.95)
Mascella / Zigomi:                      {d['jaw_to_cheeks']:.3f} (ideale 0.75-0.85)
Mascella / Tempie:                      {d['jaw_to_temples']:.3f} (ideale 1.10-1.20)
Ossa zigomatiche / Zigomi:              {d['cheekbones_to_cheeks']:.3f}

Classificazione forma:                  {d['face_shape']}
Rapporto larghezza/altezza:             {d['face_shape_ratio']:.3f}
Rapporto superiore/inferiore:           {d['upper_lower_ratio']:.3f}


【5】 PROPORZIONI VERTICALI
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Altezza fronte / Altezza viso:          {d['forehead_to_face']:.3f} (ideale ~0.33)
Linea capelli-sopracciglia / Naso:      {d['hairline_brow_ratio']:.3f}
Pupilla-bocca / Pupilla-mento:          {d['pupil_mouth_chin']:.3f} (ideale 0.35-0.38)
Occhi-bocca / Terzo medio:              {d['eyes_mouth_third']:.3f}
Occhi-naso / Lunghezza naso:            {d['eyes_to_nose_ratio']:.3f}
Bocca-mento / Naso-mento:               {d['mouth_nose_chin']:.3f}


【6】 OCCHI (DETTAGLIO COMPLETO)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Larghezza occhio SX:                    {d['eye_left_width']:.1f} px
Altezza occhio SX:                      {d['eye_left_height']:.1f} px
Rapporto L/H occhio SX:                 {d['eye_left_ratio']:.3f} (ideale 2.5-3.5)

Larghezza occhio DX:                    {d['eye_right_width']:.1f} px
Altezza occhio DX:                      {d['eye_right_height']:.1f} px
Rapporto L/H occhio DX:                 {d['eye_right_ratio']:.3f}

Distanza interoculare:                  {d['interocular_distance']:.1f} px
Interoculare / Larghezza viso:          {d['interocular_to_face']:.3f} (ideale 0.42-0.48)
Valutazione interoculare:               {'✓✓✓ IDEALE' if 0.42 <= d['interocular_to_face'] <= 0.48 else '✓✓ ACCETTABILE' if 0.38 <= d['interocular_to_face'] <= 0.52 else '✓ TOLLERABILE' if 0.35 <= d['interocular_to_face'] <= 0.55 else '✗ FUORI RANGE'}

Occhio-tempia SX:                       {d['eye_to_temple_left']:.1f} px
Occhio-tempia DX:                       {d['eye_to_temple_right']:.1f} px


【7】 SOPRACCIGLIA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Lunghezza sopracciglio SX:              {d['brow_left_length']:.1f} px
Lunghezza sopracciglio DX:              {d['brow_right_length']:.1f} px
Distanza tra sopracciglia:              {d['brow_distance']:.1f} px
Sopracciglio-occhio SX:                 {d['brow_to_eye_left']:.1f} px
Sopracciglio-occhio DX:                 {d['brow_to_eye_right']:.1f} px


【8】 NASO (ANALISI COMPLETA)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Lunghezza naso:                         {d['nose_length']:.1f} px
Larghezza naso (ali):                   {d['nose_width']:.1f} px
Larghezza narici:                       {d['nostril_width']:.1f} px
Rapporto lunghezza/larghezza:           {d['nose_ratio']:.3f}
Larghezza naso / Larghezza viso:        {d['nose_width_to_face']:.3f} (ideale 0.25-0.35)
Naso / Interoculare:                    {d['nose_to_interocular']:.3f} (ideale ~0.25)
Valutazione proporzione:                {'✓✓✓ ARMONICO' if 0.25 <= d['nose_width_to_face'] <= 0.35 else '✓✓ DISCRETO' if 0.20 <= d['nose_width_to_face'] <= 0.40 else '✓ TOLLERABILE'}


【9】 BOCCA E LABBRA (GOLDEN RATIO LABBRA)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Larghezza bocca:                        {d['mouth_width']:.1f} px
Altezza bocca:                          {d['mouth_height']:.1f} px
Rapporto larghezza/altezza:             {d['mouth_ratio']:.3f}
Larghezza bocca / Larghezza viso:       {d['mouth_to_face']:.3f} (ideale 0.38-0.50)
Bocca / Interoculare:                   {d['mouth_to_interocular']:.3f} (ideale ~1.5)

Altezza labbro superiore:               {d['upper_lip_height']:.1f} px
Altezza labbro inferiore:               {d['lower_lip_height']:.1f} px
Rapporto labbro inf./sup.:              {d['lip_ratio']:.3f} (ideale ~1.6 golden)
Golden ratio labbra:                    {'✓✓✓ ECCELLENTE' if abs(d['lip_ratio']-golden) < 0.2 else '✓✓ BUONO' if abs(d['lip_ratio']-golden) < 0.5 else '✓ ACCETTABILE' if abs(d['lip_ratio']-golden) < 0.8 else '✗ FUORI RANGE'}


【10】 ZIGOMI E MASCELLA (DEFINIZIONE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Larghezza zigomi:                       {d['cheek_width']:.1f} px
Larghezza mascella:                     {d['jaw_width']:.1f} px
Rapporto zigomi/mascella:               {d['cheek_to_jaw_ratio']:.3f} (ideale 1.10-1.30)
Altezza zigomo SX:                      {d['cheekbone_height_left']:.1f} px
Altezza zigomo DX:                      {d['cheekbone_height_right']:.1f} px

Angolo mascella SX:                     {d['angle_jaw_left']:.1f}° (ideale 120-130°)
Angolo mascella DX:                     {d['angle_jaw_right']:.1f}°
Valutazione jawline:                    {'✓✓✓ DEFINITA' if 115 <= d['angle_jaw_left'] <= 135 else '✓✓ BUONA' if 110 <= d['angle_jaw_left'] <= 140 else '✓ MORBIDA'}


【11】 CANTING (INCLINAZIONI LINEE - ideale 0°)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Inclinazione linea occhi:               {d['eye_line_angle']:.2f}°
Canting occhi (valore assoluto):        {d['eye_canting']:.2f}°
Valutazione:                            {'✓✓✓ PERFETTO' if d['eye_canting'] < 1.0 else '✓✓ OTTIMO' if d['eye_canting'] < 2.0 else '✓ LIEVE' if d['eye_canting'] < 4.0 else '✗ EVIDENTE'}

Inclinazione linea bocca:               {d['mouth_line_angle']:.2f}°
Canting bocca (valore assoluto):        {d['mouth_canting']:.2f}°
Valutazione:                            {'✓✓✓ PERFETTO' if d['mouth_canting'] < 1.0 else '✓✓ OTTIMO' if d['mouth_canting'] < 2.0 else '✓ LIEVE' if d['mouth_canting'] < 4.0 else '✗ EVIDENTE'}

Inclinazione linea mascella:            {d['jaw_line_angle']:.2f}°


【12】 SIMMETRIA (0 = perfetta simmetria, più basso meglio)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Simmetria occhi:                        {d['symmetry_eyes']:.4f}
Simmetria sopracciglia:                 {d['symmetry_brows']:.4f}
Simmetria zigomi (orizzontale):         {d['symmetry_cheeks_x']:.4f}
Simmetria mascella (orizzontale):       {d['symmetry_jaw_x']:.4f}
Simmetria verticale (occhi-bocca):      {d['symmetry_vertical']:.4f}

SCORE SIMMETRIA TOTALE:                 {d['symmetry_score_total']:.4f}
Valutazione generale:                   {'✓✓✓ ECCELLENTE' if d['symmetry_score_total'] < 0.03 else '✓✓ BUONO' if d['symmetry_score_total'] < 0.06 else '✓ MEDIO' if d['symmetry_score_total'] < 0.10 else '○ DISCRETO' if d['symmetry_score_total'] < 0.15 else '✗ ASIMMETRICO'}

--- SIMMETRIA SEPARATA PER ZONE ---
Simmetria SUPERIORE (occhi+sopracciglia):   {d['symmetry_upper']:.4f} ({'✓✓✓ ECCELLENTE' if d['symmetry_upper'] < 0.03 else '✓✓ BUONO' if d['symmetry_upper'] < 0.06 else '✓ MEDIO' if d['symmetry_upper'] < 0.10 else '✗ BASSO'})
Simmetria INFERIORE (zigomi+mascella):      {d['symmetry_lower']:.4f} ({'✓✓✓ ECCELLENTE' if d['symmetry_lower'] < 0.03 else '✓✓ BUONO' if d['symmetry_lower'] < 0.06 else '✓ MEDIO' if d['symmetry_lower'] < 0.10 else '✗ BASSO'})
"""

# Aggiungi sezione profilo se laterale presente
if lateral_data and lateral_data['profile']:
    p = lateral_data['profile']
    report += f"""

【13】 ANALISI PROFILO LATERALE ★★★
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Immagine: {lateral_data['image_path']}
Risoluzione: {lateral_data['resolution']}

Proiezione naso (profondità 3D):        {p['nose_projection']:.2f} px
Proiezione mento (profondità 3D):       {p['chin_projection']:.2f} px
Proiezione fronte (profondità 3D):      {p['forehead_projection']:.2f} px
Proiezione maxilla (labbro sup.):       {p['maxilla_projection']:.2f} px
Proiezione mandibola (mento):           {p['mandible_projection']:.2f} px
Proiezione midface (radice naso):       {p['midface_projection']:.2f} px

Differenza mento-maxilla:               {p['chin_vs_maxilla']:.3f}
Differenza midface-fronte:              {p['midface_vs_forehead']:.3f}
Classe scheletrica stimata:             {p['skeletal_class']}

Angolo naso-frontale:                   {p['nasofrontal_angle']:.1f}° (ideale ~115-135°)
Angolo naso-labiale:                    {p['nasolabial_angle']:.1f}° (U 95-110° / M 90-100°)
Angolo cervico-mentale (mento-collo):   {p['cervico_mental_angle']:.1f}° (ideale 105-130°)

Labbro sup. vs E-line:                  {p['upper_lip_to_eline']:.1f} px (segno + = anteriore alla linea)
Labbro inf. vs E-line:                  {p['lower_lip_to_eline']:.1f} px


Convessità profilo:                     {p['profile_convexity']:.3f}
Tipo profilo:                           {'✓ CONVESSO (greco)' if p['profile_convexity'] > 0.02 else '✓ RETTO (romano)' if p['profile_convexity'] > -0.02 else '○ CONCAVO'}

Rapporto naso-mento profilo:            {p['profile_nose_chin_ratio']:.3f}
Angolo profilo naso-labbra-mento:       {p['profile_angle']:.1f}° (ideale 165-175°)
"""

# Riepilogo finale
report += f"""

═══════════════════════════════════════════════════════════
                     RIEPILOGO VALUTAZIONE FINALE
═══════════════════════════════════════════════════════════
✓ Golden Ratio Viso:             {d['deviation_golden_face']:.3f} (dev. da 1.618) - {'OK' if d['deviation_golden_face'] < 0.20 else 'NO'}
✓ Thirds Rule Bilanciamento:     {d['thirds_balance']:.3f} - {'OK' if d['thirds_balance'] < 0.30 else 'NO'}
✓ Proporzioni Occhi:             {'OK' if 0.42 <= d['interocular_to_face'] <= 0.48 else 'NO'}
✓ Proporzioni Naso:              {'OK' if 0.25 <= d['nose_width_to_face'] <= 0.35 else 'NO'}
✓ Proporzioni Bocca:             {'OK' if 0.38 <= d['mouth_to_face'] <= 0.50 else 'NO'}
✓ Golden Ratio Labbra:           {'OK' if abs(d['lip_ratio']-golden) < 0.5 else 'NO'}
✓ Simmetria Generale:            {d['symmetry_score_total']:.4f} - {'ECCELLENTE' if d['symmetry_score_total'] < 0.03 else 'BUONO' if d['symmetry_score_total'] < 0.06 else 'MEDIO' if d['symmetry_score_total'] < 0.10 else 'BASSO'}
✓ Canting Occhi:                 {d['eye_canting']:.2f}° - {'PERFETTO' if d['eye_canting'] < 1.0 else 'OTTIMO' if d['eye_canting'] < 2.0 else 'LIEVE'}
✓ Angoli Mascella:               {(d['angle_jaw_left']+d['angle_jaw_right'])/2:.1f}° media - {'OK' if 115 <= d['angle_jaw_left'] <= 135 else 'NO'}
{'✓ Profilo Laterale:              ' + ('CONVESSO' if lateral_data and lateral_data['profile']['profile_convexity']>0.02 else 'RETTO' if lateral_data and lateral_data['profile']['profile_convexity']>-0.02 else 'CONCAVO') if lateral_data else ''}

TOTALE MISURE ANALIZZATE:        {len([k for k in d.keys() if isinstance(d[k], (int, float))])}+
═══════════════════════════════════════════════════════════
Fine report completo. Allega questo file per interpretazione.
═══════════════════════════════════════════════════════════
"""

# Salva report
with open('report_completo_ultra.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n" + "═" * 60)
print("✓✓✓ ANALISI COMPLETATA!")
print("═" * 60)
print(f"📄 Report salvato: report_completo_ultra.txt")
print(f"🖼️  Immagini annotate:")
print(f"   - viso_frontale_punti.jpg")
if lateral_data:
    print(f"   - viso_laterale_punti.jpg")

print(f"   - viso_frontale_punti.jpg")
if lateral_data:
    print(f"   - viso_laterale_punti.jpg")
print(f"\n📊 Totale misurazioni: {len([k for k in d.keys() if isinstance(d[k], (int, float))])}+")
print("\n✅ Allega il file .txt per interpretazione completa!")
print("═" * 60)

# Stampa anche a schermo (opzionale, commenta se troppo lungo)
print("\n" + report)



# INTERFACCIA STREAMLIT
st.title("🧬 Analisi Viso Completa - Golden Ratio")
st.write("Carica foto frontale e laterale per analisi automatica")

col1, col2 = st.columns(2)

with col1:
    frontale = st.file_uploader("📸 Foto Frontale", type=["jpg", "jpeg", "png"])
with col2:
    laterale = st.file_uploader("📸 Foto Laterale (opzionale)", type=["jpg", "jpeg", "png"])

if st.button("🔍 Analizza") and frontale:
    with st.spinner("Analisi in corso..."):
        # Salva immagini temporaneamente
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_front:
            tmp_front.write(frontale.read())
            front_path = tmp_front.name
        
        lat_path = None
        if laterale:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_lat:
                tmp_lat.write(laterale.read())
                lat_path = tmp_lat.name
        
        # ESEGUI ANALISI (usa le funzioni del tuo codice)
        frontal_data = analyze_image(front_path, "FRONTALE")
        lateral_data = analyze_image(lat_path, "LATERALE") if lat_path else None
        
        if frontal_data:
            # GENERA REPORT (usa la logica del tuo codice per creare il testo)
            # ... (copia la parte di generazione report dal tuo codice)
            
            # Download TXT
            st.download_button(
                label="📥 Scarica Report TXT",
                data=report,  # variabile report generata sopra
                file_name="analisi_completa.txt",
                mime="text/plain"
            )
            
            st.success("✅ Analisi completata!")
        else:
            st.error("❌ Viso non rilevato nella foto frontale")
        
        # Pulizia file temporanei
        os.unlink(front_path)
        if lat_path:
            os.unlink(lat_path)
