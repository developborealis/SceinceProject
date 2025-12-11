import pyrealsense2 as rs
import numpy as np
import cv2

# Найдём камеры
ctx = rs.context()
devices = ctx.query_devices()
if len(devices) < 2:
    raise RuntimeError("Нужно минимум 2 RealSense камеры")

serials = [
    devices[0].get_info(rs.camera_info.serial_number),
    devices[1].get_info(rs.camera_info.serial_number)
]

print("Используем камеры:", serials)

# Создаём пайплайны
pipes = []
profiles = []

for serial in serials:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)

    pipes.append(pipeline)
    profiles.append(profile)

# Depth scale (метры)
depth_scales = [
    profiles[0].get_device().first_depth_sensor().get_depth_scale(),
    profiles[1].get_device().first_depth_sensor().get_depth_scale()
]

print("Depth scales:", depth_scales)

try:
    while True:
        frames = [pipe.wait_for_frames() for pipe in pipes]

        images = []
        for i, f in enumerate(frames):
            color = np.asanyarray(f.get_color_frame().get_data())
            depth = np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32)
            depth = depth * depth_scales[i]  # в метры

            # нормализуем глубину для отображения
            depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
            depth_vis = depth_vis.astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

            # слева цвет, справа глубина
            combo = np.hstack((color, depth_vis))
            images.append(combo)

        final_view = np.vstack(images)  # камера 1 сверху, камера 2 снизу
        cv2.imshow("RealSense View (Color + Depth)", final_view)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC для выхода
            break

finally:
    for pipe in pipes:
        pipe.stop()
    cv2.destroyAllWindows()
