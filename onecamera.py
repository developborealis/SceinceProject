import pyrealsense2 as rs
import numpy as np
import cv2

# Инициализация контекста и проверка камеры
ctx = rs.context()
devices = ctx.query_devices()
if len(devices) == 0:
    raise RuntimeError("Не обнаружено ни одной RealSense камеры.")

serial = devices[0].get_info(rs.camera_info.serial_number)
print("Используем камеру:", serial)

# Старт пайплайна
pipeline = rs.pipeline()
config = rs.config()
config.enable_device(serial)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipeline.start(config)

# Получаем depth_scale (метры)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
print("Depth scale:", depth_scale)

try:
    while True:
        frames = pipeline.wait_for_frames()

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # Преобразуем в numpy
        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth_m = depth * depth_scale  # глубина в метрах

        # Визуализация глубины
        depth_vis = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = depth_vis.astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

        # Слева цвет, справа глубина
        combo = np.hstack((color, depth_vis))
        cv2.imshow("RealSense Single Camera (Color + Depth)", combo)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
