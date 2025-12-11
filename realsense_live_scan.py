#!/usr/bin/env python3
"""
realsense_live_scan.py

Live two-camera scanning (for человека / большой объект).
- Находит 2 RealSense камеры
- Снимает N кадров (пар)
- Оценивает extrinsics автоматически (ICP) по первым кадрам
- Инкрементально интегрирует RGBD в ScalableTSDFVolume
- Каждые K кадров извлекает mesh и показывает в Open3D visualizer

Запуск:
  python realsense_live_scan.py --frames 300 --voxel 0.008 --update_every 30

Зависимости:
  pip install pyrealsense2 open3d opencv-python numpy
"""
import argparse, time, sys
import numpy as np
import cv2
import open3d as o3d
import pyrealsense2 as rs

def find_two_devices():
    ctx = rs.context()
    devs = ctx.query_devices()
    if len(devs) < 2:
        raise RuntimeError("Требуется минимум 2 RealSense устройства.")
    return [devs[0].get_info(rs.camera_info.serial_number),
            devs[1].get_info(rs.camera_info.serial_number)]

def start_pipelines(serials, w=640, h=480, fps=30):
    pipes = {}
    profs = {}
    for s in serials:
        p = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(s)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        prof = p.start(cfg)
        pipes[s] = p
        profs[s] = prof
        print(f"Started pipeline {s}")
    return pipes, profs

def get_depth_scale(profile):
    dev = profile.get_device()
    return dev.first_depth_sensor().get_depth_scale()

def capture_pairs(pipes, profs, n_frames, warmup=5):
    serials = list(pipes.keys())
    s0, s1 = serials[0], serials[1]
    scale0 = get_depth_scale(profs[s0])
    scale1 = get_depth_scale(profs[s1])
    print("Depth scales:", scale0, scale1)
    pairs = []
    # warmup frames
    for _ in range(warmup):
        for p in pipes.values():
            p.wait_for_frames()
    for i in range(n_frames):
        try:
            f0 = pipes[s0].wait_for_frames()
            f1 = pipes[s1].wait_for_frames()
        except Exception as e:
            print("Frame wait error:", e)
            continue
        c0 = np.asanyarray(f0.get_color_frame().get_data())
        d0 = np.asanyarray(f0.get_depth_frame().get_data()).astype(np.float32) * scale0
        c1 = np.asanyarray(f1.get_color_frame().get_data())
        d1 = np.asanyarray(f1.get_depth_frame().get_data()).astype(np.float32) * scale1
        pairs.append((s0,c0,d0,s1,c1,d1))
    return pairs

def rgbd_from_numpy(color_bgr, depth_m, depth_trunc=4.0):
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    color_o3d = o3d.geometry.Image(color_rgb)
    depth_mm = (depth_m * 1000.0).astype(np.uint16)
    depth_o3d = o3d.geometry.Image(depth_mm)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, depth_o3d, depth_scale=1000.0, depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False)
    return rgbd

def pcd_from_rgbd(rgbd, intrinsic):
    return o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)

def estimate_extrinsics_by_accum_icp(pairs, intrinsic, n_accum=8, down=0.01):
    """
    Суммируем несколько облаков с каждой камеры и делаем ICP (cam1->cam0).
    """
    print("Estimating extrinsics via accumulated ICP...")
    acc0 = o3d.geometry.PointCloud()
    acc1 = o3d.geometry.PointCloud()
    n = min(n_accum, len(pairs))
    for i in range(n):
        _, c0, d0, _, c1, d1 = pairs[i]
        rgbd0 = rgbd_from_numpy(c0, d0)
        rgbd1 = rgbd_from_numpy(c1, d1)
        p0 = pcd_from_rgbd(rgbd0, intrinsic).voxel_down_sample(down)
        p1 = pcd_from_rgbd(rgbd1, intrinsic).voxel_down_sample(down)
        acc0 += p0
        acc1 += p1
    acc0.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=down*2, max_nn=30))
    acc1.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=down*2, max_nn=30))
    trans_init = np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        acc1, acc0, max_correspondence_distance=down*2, init=trans_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane())
    print("ICP result fitness:", reg.fitness, "rmse:", reg.inlier_rmse)
    return reg.transformation

def run_scan(args):
    serials = find_two_devices()
    pipes, profs = start_pipelines(serials, w=640, h=480, fps=30)
    time.sleep(0.3)
    try:
        # Get intrinsics from first pipeline color stream
        prof0 = profs[serials[0]]
        stream = prof0.get_stream(rs.stream.color)
        intr = stream.as_video_stream_profile().get_intrinsics()
        o3d_intr = o3d.camera.PinholeCameraIntrinsic(intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)
        print("Camera intrinsics:", o3d_intr)

        # We'll capture in smaller batches so we can auto-estimate extrinsics early
        total = args.frames
        batch = args.update_every
        fused_volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=args.voxel, sdf_trunc=args.voxel*4,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

        # first capture some frames to estimate extrinsics
        initial_capture = max(10, min(30, total//10))
        print(f"Capturing first {initial_capture} frames for extrinsics estimation...")
        pairs_init = capture_pairs(pipes, profs, initial_capture)
        T_cam1_to_cam0 = estimate_extrinsics_by_accum_icp(pairs_init, o3d_intr, n_accum=min(8, len(pairs_init)), down=args.icp_down)
        print("Estimated transform cam1->cam0:\n", T_cam1_to_cam0)

        # Integrate the initial frames
        print("Integrating initial frames...")
        for pair in pairs_init:
            _, c0, d0, _, c1, d1 = pair
            rgbd0 = rgbd_from_numpy(c0, d0, depth_trunc=args.depth_trunc)
            rgbd1 = rgbd_from_numpy(c1, d1, depth_trunc=args.depth_trunc)
            fused_volume.integrate(rgbd0, o3d_intr, np.linalg.inv(np.eye(4)))  # cam0 identity
            fused_volume.integrate(rgbd1, o3d_intr, np.linalg.inv(T_cam1_to_cam0))

        # Prepare visualizer window
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Live Scan (press ESC to close)", width=1024, height=768)
        geom_added = False
        mesh = None

        captured = initial_capture
        start_time = time.time()

        while captured < total:
            n_to_capture = min(batch, total - captured)
            print(f"Capturing next {n_to_capture} frames (total captured: {captured}/{total})...")
            pairs = capture_pairs(pipes, profs, n_to_capture, warmup=0)
            for pair in pairs:
                _, c0, d0, _, c1, d1 = pair
                rgbd0 = rgbd_from_numpy(c0, d0, depth_trunc=args.depth_trunc)
                rgbd1 = rgbd_from_numpy(c1, d1, depth_trunc=args.depth_trunc)
                fused_volume.integrate(rgbd0, o3d_intr, np.linalg.inv(np.eye(4)))
                fused_volume.integrate(rgbd1, o3d_intr, np.linalg.inv(T_cam1_to_cam0))
            captured += n_to_capture

            # extract mesh and update visualizer
            print("Extracting mesh from TSDF...")
            try:
                mesh = fused_volume.extract_triangle_mesh()
                mesh.compute_vertex_normals()
                mesh.paint_uniform_color([0.7, 0.7, 0.7])
            except Exception as e:
                print("Mesh extraction failed:", e)
                mesh = None

            if mesh is not None:
                if not geom_added:
                    vis.add_geometry(mesh)
                    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5))
                    geom_added = True
                else:
                    vis.clear_geometries()
                    vis.add_geometry(mesh)
                    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5))
                vis.poll_events()
                vis.update_renderer()

            elapsed = time.time() - start_time
            print(f"Progress: {captured}/{total} frames, elapsed {elapsed:.1f}s")

            # allow user to break by closing window / pressing ESC in visualizer
            if not vis.poll_events():
                print("Visualizer closed by user.")
                break

        # final extraction & save
        print("Final mesh extraction and saving to 'scan_result.ply' ...")
        final_mesh = fused_volume.extract_triangle_mesh()
        final_mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh("scan_result.ply", final_mesh)
        print("Saved scan_result.ply (open in MeshLab/CloudCompare).")

        vis.run()
        vis.destroy_window()

    finally:
        print("Stopping pipelines...")
        for p in pipes.values():
            p.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=300, help="Количество пар кадров для захвата.")
    parser.add_argument("--voxel", type=float, default=0.008, help="Voxel length (м). 0.008 ~ 8мм — для человека.")
    parser.add_argument("--update_every", type=int, default=30, help="Интегрировать и обновлять рендер каждые K кадров.")
    parser.add_argument("--depth_trunc", type=float, default=4.0, help="Depth trunc (м)")
    parser.add_argument("--icp_down", type=float, default=0.02, help="downsample for initial ICP (м)")
    args = parser.parse_args()
    run_scan(args)
