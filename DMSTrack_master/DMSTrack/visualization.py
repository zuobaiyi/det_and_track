import os
import numpy as np
import open3d as o3d
import time
import json
from scipy.spatial.transform import Rotation as R

from V2V4Real.opencood.utils import box_utils, common_utils
from V2V4Real.opencood.visualization.vis_utils import color_encoding, bbx2linset, LineMesh

import random
from AB3DMOT.Xinshuo_PyToolbox.xinshuo_visualization import random_colors


def transform_tracking_boxes(ab3dmot_tracking_results):
  tracks = ab3dmot_tracking_results[:, :7]
  #print('tracks: ', tracks)

  # ab3dmot kitti to v2v4real: swapping yz
  tracks = np.concatenate([tracks[:, 0:4], tracks[:, 5:6], tracks[:, 4:5], tracks[:, 6:7]], axis=1)
  #print('tracks: ', tracks)

  # [h,w,l,x,y,z,theta] to [x, y, z, h, w, l, theta]
  tracks = np.concatenate([tracks[:, 3:6], tracks[:, 0:3], tracks[:, 6:7]], axis=1)
  #print('tracks: ', tracks)

  # to corners
  tracks = box_utils.boxes_to_corners_3d(tracks, order='hwl')
  #print('tracks: ', tracks)
  
  return tracks


def transform_gt_boxes(gt_boxes):
  # ab3dmot kitti to v2v4real: swapping yz
  #print('gt_boxes: ', gt_boxes)
  gt_boxes = np.concatenate([gt_boxes[:, 0:1], gt_boxes[:, 2:3], gt_boxes[:, 1:2], gt_boxes[:, 3:7]], axis=1)
  #print('gt_boxes: ', gt_boxes)

  #  [x, y, z, theta, l, w, h] to [x, y, z, h, w, l, theta]
  gt_boxes = np.concatenate([gt_boxes[:, 0:3], gt_boxes[:, 6:7], gt_boxes[:, 5:6], gt_boxes[:, 4:5], gt_boxes[:, 3:4]], axis=1)
  #print('gt_boxes: ', gt_boxes)

  # to corners
  gt_boxes = box_utils.boxes_to_corners_3d(gt_boxes, order='hwl')
  #print('gt_boxes: ', gt_boxes)

  return gt_boxes


def load_nuscenes_sensor_params(pcd_dir, frame_id):
  """
  Load nuScenes sensor parameters (calibrated_sensor and ego_pose) for a given point cloud file.
  
  Args:
    pcd_dir: point cloud directory
    frame_id: frame ID to map to pcd file
  
  Returns:
    dict with keys: 'calibrated_sensor', 'ego_pose', 'sample_data_token', or None if not found
  """
  try:
    # Load nuScenes data
    nuscenes_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(pcd_dir))), 'v1.0-mini')
    if not os.path.exists(nuscenes_dir):
      # Try alternative path
      nuscenes_dir = os.path.join(os.path.dirname(pcd_dir), '..', 'v1.0-mini')
      if not os.path.exists(nuscenes_dir):
        return None
    
    # Load JSON files
    with open(os.path.join(nuscenes_dir, 'sample_data.json'), 'r') as f:
      sample_data_list = json.load(f)
    
    with open(os.path.join(nuscenes_dir, 'calibrated_sensor.json'), 'r') as f:
      calibrated_sensors = json.load(f)
    
    with open(os.path.join(nuscenes_dir, 'ego_pose.json'), 'r') as f:
      ego_poses = json.load(f)
    
    # Create index
    calibrated_sensor_dict = {s['token']: s for s in calibrated_sensors}
    ego_pose_dict = {e['token']: e for e in ego_poses}
    
    # Get point cloud file
    pcd_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith('.bin')])
    if frame_id >= len(pcd_files):
      return None
    
    pcd_name = pcd_files[frame_id]
    timestamp = pcd_name.split('__')[-1].replace('.pcd.bin', '')
    
    # Find matching sample_data
    for sd in sample_data_list:
      filename = sd.get('filename', '')
      if 'LIDAR_TOP' in filename and timestamp in filename:
        calib_token = sd.get('calibrated_sensor_token')
        ego_token = sd.get('ego_pose_token')
        
        result = {
          'sample_data_token': sd['token'],
          'calibrated_sensor': calibrated_sensor_dict.get(calib_token) if calib_token else None,
          'ego_pose': ego_pose_dict.get(ego_token) if ego_token else None
        }
        return result
    
    return None
  except Exception as e:
    print(f'[WARN] Failed to load nuScenes sensor params: {e}')
    return None


def load_pcd(detection_feature_path, global_timestamp_index, pcd_dir=None, frame_id=None):
  """
  Load point cloud from file
  
  Args:
    detection_feature_path: original detection feature path (for V2V4Real format)
    global_timestamp_index: global timestamp index (for V2V4Real format)
    pcd_dir: custom point cloud directory (for nuScenes format)
    frame_id: frame ID (for nuScenes format, used to map to pcd file)
  """
  # Try custom point cloud directory first (for nuScenes)
  if pcd_dir is not None and frame_id is not None:
    # Get all pcd files sorted
    if not os.path.exists(pcd_dir):
      print(f'[WARN] Point cloud directory does not exist: {pcd_dir}')
      return None
    
    pcd_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith('.bin')])
    if len(pcd_files) == 0:
      print(f'[WARN] No .bin files found in {pcd_dir}')
      return None
    
    if frame_id >= len(pcd_files):
      print(f'[WARN] Frame ID {frame_id} >= number of pcd files ({len(pcd_files)}), using last file')
      frame_id = len(pcd_files) - 1
    
    pcd_file = os.path.join(pcd_dir, pcd_files[frame_id])
    if os.path.exists(pcd_file):
      # Load binary point cloud file
      # nuScenes format: (x, y, z, intensity, ring_index) - 5 values per point
      try:
        data = np.fromfile(pcd_file, dtype=np.float32)
        
        # Try nuScenes format first (5 values per point)
        if len(data) % 5 == 0:
          pcd_full = data.reshape(-1, 5)
          # Extract only (x, y, z, intensity), drop ring_index
          pcd = pcd_full[:, :4]
          if len(pcd) > 0:
            print(f'[INFO] Loaded nuScenes point cloud: {pcd.shape[0]} points from {pcd_files[frame_id]}')
            return pcd
          else:
            print(f'[WARN] Point cloud file {pcd_files[frame_id]} is empty')
        # Fallback to 4 values per point format
        elif len(data) % 4 == 0:
          pcd = data.reshape(-1, 4)
          if len(pcd) > 0:
            print(f'[INFO] Loaded point cloud: {pcd.shape[0]} points from {pcd_files[frame_id]}')
            return pcd
          else:
            print(f'[WARN] Point cloud file {pcd_files[frame_id]} is empty')
        else:
          print(f'[WARN] Point cloud file {pcd_files[frame_id]} has invalid size: {len(data)}, expected multiple of 4 or 5')
      except Exception as e:
        print(f'[ERROR] Failed to load point cloud from {pcd_files[frame_id]}: {e}')
    else:
      print(f'[WARN] Point cloud file not found: {pcd_files[frame_id]}')
    
  # Try original V2V4Real format
  pcd_file = os.path.join(detection_feature_path, '%04d_pcd.npy' % global_timestamp_index)
  if os.path.exists(pcd_file):
    pcd = np.load(pcd_file)
    #print('pcd.shape: ', pcd.shape) # (49274, 4)
    return pcd
  
  # Return None if file doesn't exist (will be handled in visualization)
  print(f'[WARN] Point cloud file not found, returning None')
  return None


def transform_detection_boxes(dets_frame_dict):
  '''
  Input:
    dets_frame_dict: {cav_id: {'dets': dets, 'info': info}}
      dets: [h,w,l,x,y,z,theta] in ab3dmot coordinate
      info: [0, 2, 0, 0, 0, 0, score]
  Output:
    det_boxes_dict: {cav_id: (N, 8, 3)} in v2v4real coordinate
  '''
  #print('dets_frame_dict: ', dets_frame_dict)
  det_boxes_dict = {}
  for cav_id in dets_frame_dict.keys():
    det_boxes = dets_frame_dict[cav_id]['dets']
    #print('det_boxes: ', det_boxes)
    
    # ab3dmot kitti to v2v4real: swapping yz
    det_boxes = np.concatenate([det_boxes[:, 0:4], det_boxes[:, 5:6], det_boxes[:, 4:5], det_boxes[:, 6:7]], axis=1)
    #print('det_boxes: ', det_boxes)

    # [h,w,l,x,y,z,theta] to [x, y, z, h, w, l, theta]
    det_boxes = np.concatenate([det_boxes[:, 3:6], det_boxes[:, 0:3], det_boxes[:, 6:7]], axis=1)
    #print('det_boxes: ', det_boxes)

    # to corners
    det_boxes = box_utils.boxes_to_corners_3d(det_boxes, order='hwl')
    #print('det_boxes: ', det_boxes)

    det_boxes_dict[cav_id] = det_boxes

  return det_boxes_dict
  

def text_3d(text, pos, direction=None, degree=-45.0, density=1,
  font='usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', font_size=200, text_color=(255, 255, 255)):
    """
    Generate a 3D text point cloud used for visualization.
    :param text: content of the text
    :param pos: 3D xyz position of the text upper left corner
    :param direction: 3D normalized direction of where the text faces
    :param degree: in plane rotation of text
    :param font: Name of the font - change it according to your system
    :param font_size: size of the font
    :return: o3d.geoemtry.PointCloud object
    """
    if direction is None:
        direction = (0., 0., 1.)

    from PIL import Image, ImageFont, ImageDraw
    from pyquaternion import Quaternion

    font_obj = ImageFont.truetype(font, font_size * density)
    #font_obj = ImageFont.load_default()
    
    font_dim = font_obj.getsize(text)

    img = Image.new('RGB', font_dim, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((0, 0), text, font=font_obj, fill=text_color)
    img = np.asarray(img)

    # keep non-background pixels
    #img_mask = img[:, :, 0] < 128
    img_mask = np.sum(img, axis=2) < 255 * 3

    indices = np.indices([*img.shape[0:2], 1])[:, img_mask, 0].reshape(3, -1).T

    pcd = o3d.geometry.PointCloud()
    pcd.colors = o3d.utility.Vector3dVector(img[img_mask, :].astype(float) / 255.0)
    pcd.points = o3d.utility.Vector3dVector(indices / 100.0 / density)

    raxis = np.cross([0.0, 0.0, 1.0], direction)
    if np.linalg.norm(raxis) < 1e-6:
        raxis = (0.0, 0.0, 1.0)
    trans = (Quaternion(axis=raxis, radians=np.arccos(direction[2])) *
             Quaternion(axis=direction, degrees=degree)).transformation_matrix
    trans[0:3, 3] = np.asarray(pos)
    pcd.transform(trans)
    return pcd


def custom_draw_geometry(pcd_list, boxes_list, seq_name):
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    #vis.create_window(width=640, height=480)
    #vis.create_window(width=1792, height=665)


    opt = vis.get_render_option()
    opt.line_width = 20
    opt.background_color = np.asarray([0.05, 0.05, 0.1])  # 深蓝灰色背景，与点云形成对比
    opt.point_size = 3.0  # 增大点云大小，使点云更清晰可见
    opt.show_coordinate_frame = False  # 不显示坐标轴

    ctr = vis.get_view_control()
    camera_params = ctr.convert_to_pinhole_camera_parameters()
    #print('original camera_params.extrinsic: ', camera_params.extrinsic)

    # 添加点云和边界框到可视化
    for pcd in pcd_list:
        if len(pcd.points) > 0:
            vis.add_geometry(pcd)
            # 调试信息：打印点云信息
            points = np.asarray(pcd.points)
            print(f'[DEBUG] Added point cloud: {len(points)} points')
            print(f'[DEBUG] Point cloud bounds: min={points.min(axis=0)}, max={points.max(axis=0)}')
            print(f'[DEBUG] Point cloud center: {points.mean(axis=0)}')
        else:
            print(f'[WARN] Empty point cloud, skipping')

    for boxes in boxes_list:
        for ele in boxes:
            vis.add_geometry(ele)

    ctr = vis.get_view_control()
    
    # 设置BEV（鸟瞰图）视角：从雷达坐标系上方往下看
    # 雷达坐标系：X向前，Y向左，Z向上
    # 点云已经做了X轴取反转换（left->right hand），所以显示时：
    # - X轴：向右（取反后）
    # - Y轴：向前（保持不变）
    # - Z轴：向上（保持不变）
    
    # 计算点云范围以确定合适的视角
    if len(pcd_list) > 0 and len(pcd_list[0].points) > 0:
        points = np.asarray(pcd_list[0].points)
        if len(points) > 0:
            # 计算点云的边界框和中心
            min_bound = points.min(axis=0)
            max_bound = points.max(axis=0)
            center = (min_bound + max_bound) / 2
            size = max_bound - min_bound
            max_size = np.max(size[:2])  # X-Y平面的最大尺寸
            
            # 调试信息
            print(f'[DEBUG] Point cloud in visualization:')
            print(f'  Center: {center}')
            print(f'  Size: {size}')
            print(f'  Max size (XY): {max_size:.2f}')
            print(f'  Bounds: min={min_bound}, max={max_bound}')
            
            # 设置BEV（鸟瞰图）视角：从上往下看
            # 计算合适的相机高度
            if max_size > 300:
                camera_height = max_size * 0.8
            elif max_size > 100:
                camera_height = max_size * 1.0
            else:
                camera_height = max(max_size * 1.5, 20.0)
            print(f'[DEBUG] Calculated camera height: {camera_height:.2f} (max_size: {max_size:.2f})')
            
            # 点云中心
            lookat_point = center.copy()
            
            # 方法：直接构建BEV外参矩阵，确保点云中心在视野中心
            camera_params = ctr.convert_to_pinhole_camera_parameters()
            # nuScenes雷达坐标系（原始）：X向前，Y向左，Z向上（左手系）
            # 点云X轴取反后：X向后，Y向左，Z向上
            # BEV相机坐标系：X向右，Y向下，Z向前（从上往下看）
            
            # 构建BEV旋转矩阵
            # 从点云坐标系（X向后，Y向左，Z向上）到BEV相机坐标系（X向右，Y向下，Z向前）
            # 点云X（向后） -> 相机X（向右）：需要取反，所以相机X = -点云X
            # 点云Y（向左） -> 相机Z（向前）：需要取反，所以相机Z = -点云Y
            # 点云Z（向上） -> 相机Y（向下）：需要取反，所以相机Y = -点云Z
            bev_rotation = np.array([
                [-1, 0, 0],   # 相机X = -点云X（向后->向右）
                [0, 0, -1],   # 相机Y = -点云Z（向上->向下）
                [0, -1, 0]    # 相机Z = -点云Y（向左->向前）
            ])
            
            # 构建完整的外参矩阵
            # 外参矩阵：从世界坐标系到相机坐标系
            # 为了让点云中心在相机视野中心，我们需要：
            # - 点云中心在相机坐标系中应该在(0, 0, d)的位置（d是距离）
            # - 所以：T_camera = -R @ T_center
            # 这样点云中心在相机坐标系中是原点（X=0, Y=0），在视野中心
            bev_extrinsic = np.eye(4)
            bev_extrinsic[0:3, 0:3] = bev_rotation
            # 平移使得点云中心在相机坐标系的原点（X=0, Y=0）
            bev_extrinsic[0:3, 3] = -bev_rotation @ center
            
            # 相机在世界坐标系中的位置（在点云中心正上方）
            # 这个位置用于调试信息，但不直接用于外参矩阵计算
            camera_world_pos = np.array([center[0], center[1], center[2] + camera_height])
            
            # 应用BEV外参矩阵
            camera_params = ctr.convert_to_pinhole_camera_parameters()
            camera_params.extrinsic = bev_extrinsic
            ctr.convert_from_pinhole_camera_parameters(camera_params)
            
            # 调整缩放
            if max_size > 0:
                zoom_factor = max(0.2, min(0.8, 300.0 / max_size))
            else:
                zoom_factor = 0.5
            ctr.set_zoom(zoom_factor)
            
            # 验证点云中心是否在视野中心
            final_params = ctr.convert_to_pinhole_camera_parameters()
            final_extrinsic = final_params.extrinsic
            
            # 计算点云中心在相机坐标系中的位置
            center_homogeneous = np.append(center, 1.0)
            center_camera = final_extrinsic @ center_homogeneous
            
            # 点云中心应该在相机坐标系的原点（X=0, Y=0），Z是距离
            print(f'[DEBUG] Point cloud center in camera coordinates: {center_camera[:3]}')
            if abs(center_camera[0]) > 0.1 or abs(center_camera[1]) > 0.1:
                print(f'[WARN] Point cloud center not at origin in camera coords, adjusting...')
                # 重新计算平移
                final_extrinsic[0:3, 3] = -bev_rotation @ center
                final_params.extrinsic = final_extrinsic
                ctr.convert_from_pinhole_camera_parameters(final_params)
                # 重新验证
                center_camera = final_extrinsic @ center_homogeneous
                print(f'[DEBUG] After adjustment: {center_camera[:3]}')
            
            print(f'[DEBUG] BEV camera setup:')
            print(f'  Camera world position (above center): {camera_world_pos}')
            print(f'  Point cloud center: {center}')
            print(f'  Camera height: {camera_height:.2f}')
            print(f'  Zoom factor: {zoom_factor:.3f}')
            
            # 验证相机参数
            final_params = ctr.convert_to_pinhole_camera_parameters()
            print(f'  Final camera extrinsic translation: {final_params.extrinsic[0:3, 3]}')
            print(f'  Final camera extrinsic rotation:')
            print(f'    X-axis: {final_params.extrinsic[0, :3]} (expected: [1, 0, 0])')
            print(f'    Y-axis: {final_params.extrinsic[1, :3]} (expected: [0, 0, -1])')
            print(f'    Z-axis: {final_params.extrinsic[2, :3]} (expected: [0, -1, 0])')
            
            # 检查旋转矩阵是否正确，如果不正确则强制设置
            # BEV视角：相机X=-点云X（向后->向右），相机Y=-点云Z（向上->向下），相机Z=-点云Y（向左->向前）
            expected_rotation = np.array([
                [-1, 0, 0],   # 相机X = -点云X（向后->向右）
                [0, 0, -1],   # 相机Y = -点云Z（向上->向下）
                [0, -1, 0]    # 相机Z = -点云Y（向左->向前）
            ])
            actual_rotation = final_params.extrinsic[0:3, 0:3]
            rotation_diff = np.abs(actual_rotation - expected_rotation).max()
            if rotation_diff > 0.1:
                print(f'[WARN] Rotation matrix incorrect (diff: {rotation_diff:.3f}), forcing BEV view')
                # 强制设置正确的BEV外参矩阵
                final_params.extrinsic[0:3, 0:3] = expected_rotation
                final_params.extrinsic[0:3, 3] = bev_extrinsic[0:3, 3]
                ctr.convert_from_pinhole_camera_parameters(final_params)
                print(f'[INFO] BEV rotation matrix corrected')
            print(f'  Final camera extrinsic rotation (Z-axis): {final_params.extrinsic[2, :3]}')
            print(f'  Expected Z-axis for BEV: [0, -1, 0] (forward, looking down)')
    else:
        print('[WARN] No point cloud found in pcd_list, using default view')
        # 如果没有点云，使用默认BEV设置
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([0, 0, 1])
        ctr.set_zoom(0.5)
    
    # 可选：如果存在保存的相机参数文件，可以加载（但会被BEV设置覆盖）
    # camera_file = 'ScreenCamera_for_video_val_%s.json' % seq_name
    # script_dir = os.path.dirname(os.path.abspath(__file__))
    # new_camera_params_file = os.path.join(script_dir, 'visualization_parameters', camera_file)
    # if os.path.exists(new_camera_params_file):
    #     try:
    #         new_camera_params = o3d.io.read_pinhole_camera_parameters(new_camera_params_file)
    #         current_params = ctr.convert_to_pinhole_camera_parameters()
    #         if (new_camera_params.intrinsic.width == current_params.intrinsic.width and 
    #             new_camera_params.intrinsic.height == current_params.intrinsic.height):
    #             ctr.convert_from_pinhole_camera_parameters(new_camera_params)
    #     except Exception as e:
    #         print(f'[WARN] Failed to load camera parameters: {e}')



    return vis


def offscreen_render(pcd_list, boxes_list):
  render = o3d.visualization.rendering.OffscreenRenderer(640, 480)
  render.scene.set_background([0, 0, 0, 0])
  
  for pcd in pcd_list:
    render.scene.add_geometry(pcd)

  for boxes in boxes_list:
    for ele in boxes:
      render.scene.add_geometry(ele)

  img_o3d = render.render_to_image()
  img = np.array(img_o3d)
  print('img.shape: ', img.shape) # (681, 1792, 3)
  print('np.mean(img): ', np.mean(img))
  print('np.min(img): ', np.min(img))
  print('np.max(img): ', np.max(img))

  assert False


def bbx2linset_color_coded_id(bbx_corner, color_map, ids, order='hwl'):
    """
    Convert the torch tensor bounding box to o3d lineset for visualization.

    Parameters
    ----------
    bbx_corner : torch.Tensor
        shape: (n, 8, 3).

    order : str
        The order of the bounding box if shape is (n, 7)

    color_map : 
        
    ids : (n)

    Returns
    -------
    line_set : list
        The list containing linsets.
    """
    if not isinstance(bbx_corner, np.ndarray):
        bbx_corner = common_utils.torch_tensor_to_numpy(bbx_corner)

    if len(bbx_corner.shape) == 2:
        bbx_corner = box_utils.boxes_to_corners_3d(bbx_corner,
                                                   order)

    # Our lines span from points 0 to 1, 1 to 2, 2 to 3, etc...
    lines = [[0, 1], [1, 2], [2, 3], [0, 3],
             [4, 5], [5, 6], [6, 7], [4, 7],
             [0, 4], [1, 5], [2, 6], [3, 7]]

    ids = ids.astype(int)
    color_per_object = [color_map[id*5566%len(color_map)] for id in ids]
    #print('color_per_object: ', color_per_object)

    # Use the same color for all lines
    #colors = [list(color) for _ in range(len(lines))]
    color_per_object = [ [list(color) for _ in range(len(lines))] for color in color_per_object]



    bbx_linset = []

    for i in range(bbx_corner.shape[0]):
        bbx = bbx_corner[i]
        # o3d use right-hand coordinate
        bbx[:, :1] = - bbx[:, :1]

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(bbx)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        #line_set.colors = o3d.utility.Vector3dVector(colors)
        line_set.colors = o3d.utility.Vector3dVector(color_per_object[i])

        #line_mesh1 = LineMesh(np.array(bbx), lines, colors, radius=0.1)
        line_mesh1 = LineMesh(np.array(bbx), lines, color_per_object[i], radius=0.1)
        line_mesh1_geoms = line_mesh1.cylinder_segments

        bbx_linset += [*line_mesh1_geoms]

    return bbx_linset


def visualize_single_sample_output_gt(
  seq_name,
  pred_tensor,
  gt_tensor,
  pcd,
  show_vis=True,
  save_vis=False,
  save_path='',
  mode='constant',
  det_boxes_dict=None,
  gt_ids=None,
  trk_ids=None,
  matched_detection_id_dict=None,
  learnable_R_dict=None,
  track_P=None):
    """
    Visualize the prediction, groundtruth with point cloud together.

    Parameters
    ----------
    pred_tensor : torch.Tensor
        (N, 8, 3) prediction.

    gt_tensor : torch.Tensor
        (N, 8, 3) groundtruth bbx

    pcd : torch.Tensor
        PointCloud, (N, 4).

    show_vis : bool
        Whether to show visualization.

    save_path : str
        Save the visualization results to given path.

    mode : str
        Color rendering mode.

    # for my DMSTrack
    det_boxes_dict: {cav_id: (N, 8, 3)}
    """
    # MY_DEBUG
    visualization_for_video = True
    include_text_for_debug = False

    # for paper figure
    color_map_1 = {
      'gt': (0, 1, 0), # green
      'trk': (1, 0, 0), # red
      'ego': (1, 1, 0), # yellow
      '1': (0, 1, 1) # cyan
    }
    color_map_255 = {
      'gt': (0, 255, 0), # green
      'trk': (255, 0, 0), # red
      'ego': (255, 255, 0), # yellow
      '1': (0, 255, 255) # cyan
    }
    # for text go up
    text_coordinate_map = {
      'gt': 1,
      'trk': 3,
      'ego': 5,
      '1': 6
    }
    # for accompanying video, color coded tracking id
    random.seed(0)
    max_color = 30
    random_color_map = random_colors(max_color)


    origin_lidar = pcd
    if not isinstance(pcd, np.ndarray):
        origin_lidar = common_utils.torch_tensor_to_numpy(pcd)

    # 点云颜色编码
    # 由于强度值较低，使用增强的颜色编码或固定颜色
    intensity = origin_lidar[:, -1] if mode == 'intensity' else origin_lidar[:, -1]
    
    # 如果强度值范围太小，使用固定颜色或增强的颜色编码
    intensity_min = np.min(intensity)
    intensity_max = np.max(intensity)
    intensity_range = intensity_max - intensity_min
    
    # 在X轴取反之前计算颜色（使用原始Z坐标）
    z_values_before_transform = origin_lidar[:, 2].copy()
    
    # left -> right hand (X轴取反)
    origin_lidar[:, :1] = -origin_lidar[:, :1]
    
    # 使用Z坐标来生成颜色，使点云可见
    z_min, z_max = z_values_before_transform.min(), z_values_before_transform.max()
    z_range = z_max - z_min
    if z_range > 1e-6:
        z_normalized = (z_values_before_transform - z_min) / z_range
    else:
        z_normalized = np.ones_like(z_values_before_transform) * 0.5
    
    # 使用蓝绿色渐变：从深蓝色（低）到亮绿色（高）
    origin_lidar_intcolor = np.zeros((len(intensity), 3))
    origin_lidar_intcolor[:, 0] = 0.2 + z_normalized * 0.4  # R: 基于高度，范围[0.2, 0.6]
    origin_lidar_intcolor[:, 1] = 0.5 + z_normalized * 0.4  # G: 基于高度，范围[0.5, 0.9]
    origin_lidar_intcolor[:, 2] = 0.8 - z_normalized * 0.3  # B: 基于高度，范围[0.5, 0.8]
    origin_lidar_intcolor = np.clip(origin_lidar_intcolor, 0, 1)
    print(f'[INFO] Height-based coloring: Z[{z_min:.2f}, {z_max:.2f}], color[{origin_lidar_intcolor.min():.3f}, {origin_lidar_intcolor.max():.3f}]')
    
    o3d_pcd = o3d.geometry.PointCloud()
    o3d_pcd.points = o3d.utility.Vector3dVector(origin_lidar[:, :3])
    o3d_pcd.colors = o3d.utility.Vector3dVector(origin_lidar_intcolor)
    
    # 调试信息：检查点云数据
    points_check = np.asarray(o3d_pcd.points)
    if len(points_check) > 0:
        print(f'[DEBUG] Point cloud created: {len(points_check)} points')
        print(f'[DEBUG] Points shape: {points_check.shape}')
        print(f'[DEBUG] Points range: X[{points_check[:, 0].min():.2f}, {points_check[:, 0].max():.2f}], '
              f'Y[{points_check[:, 1].min():.2f}, {points_check[:, 1].max():.2f}], '
              f'Z[{points_check[:, 2].min():.2f}, {points_check[:, 2].max():.2f}]')
        print(f'[DEBUG] Colors shape: {origin_lidar_intcolor.shape}, range: [{origin_lidar_intcolor.min():.2f}, {origin_lidar_intcolor.max():.2f}]')
    else:
        print(f'[ERROR] Point cloud is empty!')
    
    pcd_list = [o3d_pcd]


    if visualization_for_video:
      oabbs_pred = bbx2linset_color_coded_id(pred_tensor, random_color_map, trk_ids)
      oabbs_gt = []
    else: # for paper figure or debug
      oabbs_pred = bbx2linset(pred_tensor, color=color_map_1['trk'])
      oabbs_gt = bbx2linset(gt_tensor, color=color_map_1['gt'])


    boxes_list = [oabbs_pred,  oabbs_gt]


    if not visualization_for_video:
      # for paper figure or debug
      # include det box and id in each cav
      if det_boxes_dict is not None:
        for cav_id in det_boxes_dict.keys():
          oabbs_det = bbx2linset(det_boxes_dict[cav_id], color=color_map_1[cav_id])
          boxes_list.append(oabbs_det)

          if include_text_for_debug:
            det_boxes = det_boxes_dict[cav_id]
            for i in range(det_boxes.shape[0]):
              R_diagonal = np.diag((learnable_R_dict[cav_id][i]).detach().cpu().numpy())
              R_mean = np.mean(R_diagonal)
              R_str = '/'.join(['%.2f' % r for r in R_diagonal])

              #text = str(i) + ' R: %.2f' % R_mean
              #text = '   ' + 'avg diag(R): %.2f' % R_mean
              #text += ' / ' + R_str
              text = '   ' + '%.2f' % R_mean

              pos = det_boxes[i, text_coordinate_map[cav_id], :3]
              det_id_text_3d = text_3d(text, pos, text_color=color_map_255[cav_id])
              pcd_list.append(det_id_text_3d)


      # include gt id and track id
      if include_text_for_debug:
        if gt_ids is not None:
          for i in range(gt_tensor.shape[0]):
            text = '   ' + 'ground-truth ID: ' + str(int(gt_ids[i]))
            pos = gt_tensor[i, text_coordinate_map['gt'], :3]
            gt_id_text_3d = text_3d(text, pos, text_color=color_map_255['gt'])
            #pcd_list.append(gt_id_text_3d)
        if trk_ids is not None:
          for i in range(pred_tensor.shape[0]):
            # include track's matched detection info
            ego_det_id = matched_detection_id_dict[i]['ego']
            cav_1_det_id = matched_detection_id_dict[i]['1']
            # include track's state covariance P
            P_diagonal = np.diag(track_P[i])
            P_mean = np.mean(P_diagonal)
            P_str = '/'.join(['%.2f' % p for p in P_diagonal])

            #text = str(int(trk_ids[i])) + ' ego: %d, cav_1: %d' % (ego_det_id, cav_1_det_id) + ' P: %.2f' % P_mean
            #text = '   ' + 'tracking ID: ' + str(int(trk_ids[i])) + '  , avg diag(Sigma): %.2f' % P_mean
            #text += ' / ' + P_str
            text = '   ' + '%.2f' % P_mean

            pos = pred_tensor[i, text_coordinate_map['trk'], :3]
            trk_id_text_3d = text_3d(text, pos, text_color=color_map_255['trk'])
            #pcd_list.append(trk_id_text_3d)



    if show_vis:
        #custom_draw_geometry(o3d_pcd, oabbs_pred, oabbs_gt)
        vis = custom_draw_geometry(pcd_list, boxes_list, seq_name)
        vis.run()
        vis.destroy_window()
    if False and save_vis:
        # does not work
        assert False
        offscreen_render(pcd_list, boxes_list)
    if save_vis:
        vis = custom_draw_geometry(pcd_list, boxes_list, seq_name)
        vis.poll_events()
        vis.update_renderer()
        #time.sleep(10)
        o3d_screenshot_mat = vis.capture_screen_float_buffer(True)
        # scale and convert to uint8 type
        o3d_screenshot_mat = (255.0 * np.asarray(o3d_screenshot_mat)).astype(np.uint8)
        #print('o3d_screenshot_mat.shape: ', o3d_screenshot_mat.shape) # (681, 1792, 3)
        #print('np.mean(o3d_screenshot_mat): ', np.mean(o3d_screenshot_mat))
        #print('np.min(o3d_screenshot_mat): ', np.min(o3d_screenshot_mat))
        #print('np.max(o3d_screenshot_mat): ', np.max(o3d_screenshot_mat))
        # originally above all 0, set capture_screen_float_buffer(True) to see real values

        # save to image file
        import PIL
        image = PIL.Image.fromarray(o3d_screenshot_mat , "RGB")
        image.save(save_path)
        vis.destroy_window()


def visualize(show_vis, save_vis, save_vis_dir, ab3dmot_tracking_results, gt_boxes, gt_ids, 
    dets_frame_dict,
    detection_feature_path, seq_name, frame, global_timestamp_index, 
    matched_detection_id_dict, learnable_R_dict, track_P, pcd_dir=None):
  '''
  Transform the input to v2v4real coordinate, 
  visulize tracking results and ground-truth boxes

  Input:
    show_vis: show open3d interactive visualization
    save_vis: save image and video visualization
    save_vis_dir: directory to save image and video visualization 
    ab3dmot_tracking_results: numpy [N, 15] in ab3dmot coordinate
      [h,w,l,x,y,z,theta] + [tracking_id] + [0, 2, 0, 0, 0, 0] + [score]
    gt_boxes: numpy (N, 7):
      same order of kalman filter state in ab3dmot coordinate:
      [x, y, z, theta, l, w, h]
    gt_ids: numpy (N)
    dets_frame_dict: {cav_id: {'dets': dets, 'info': info}}
      dets: [h,w,l,x,y,z,theta] in ab3dmot coordinate
      info: [0, 2, 0, 0, 0, 0, score]

  Target:
    pred_tensor : torch.Tensor or numpy
        (N, 8, 3) prediction.
    gt_tensor : torch.Tensor or numpy
        (N, 8, 3) groundtruth bbx
    pcd : torch.Tensor or numpy
        PointCloud, (N, 4)
    det_boxes_dict: {cav_id: (N, 8, 3)} in v2v4real coordinate
  '''
  trk_boxes = transform_tracking_boxes(ab3dmot_tracking_results)
  trk_ids = ab3dmot_tracking_results[:, 7]
  gt_boxes = transform_gt_boxes(gt_boxes)
  pcd = load_pcd(detection_feature_path, global_timestamp_index, pcd_dir=pcd_dir, frame_id=frame)
  
  # 检查点云是否加载成功
  if pcd is None:
    print(f'[WARN] No point cloud loaded for frame {frame}, skipping visualization')
    return
  
  # 放大点云和边界框坐标2倍（只放大x, y, z坐标，不放大其他属性）
  scale_factor = 2.0
  if pcd is not None and pcd.shape[1] >= 3:
    pcd = pcd.copy()
    pcd[:, :3] = pcd[:, :3] * scale_factor
  
  # 同时放大边界框的位置坐标（前3列是位置：x, y, z）
  if trk_boxes.shape[0] > 0:
    trk_boxes = trk_boxes.copy()
    trk_boxes[:, :3] = trk_boxes[:, :3] * scale_factor
  if gt_boxes.shape[0] > 0:
    gt_boxes = gt_boxes.copy()
    gt_boxes[:, :3] = gt_boxes[:, :3] * scale_factor

  det_boxes_dict = transform_detection_boxes(dets_frame_dict)
  # 放大检测框的位置坐标
  if det_boxes_dict:
    for cav_id in det_boxes_dict:
      if det_boxes_dict[cav_id].shape[0] > 0:
        det_boxes_dict[cav_id] = det_boxes_dict[cav_id].copy()
        # det_boxes_dict 是 (N, 8, 3) 格式，需要放大所有点的坐标
        det_boxes_dict[cav_id] = det_boxes_dict[cav_id] * scale_factor

  save_file_name = 'seq_%s_frame_%04d.png' % (seq_name, frame)
  save_path = os.path.join(save_vis_dir, save_file_name)
  print(save_file_name)

  visualize_single_sample_output_gt(seq_name, trk_boxes, gt_boxes, pcd, show_vis=show_vis, save_vis=save_vis, save_path=save_path, det_boxes_dict=det_boxes_dict, gt_ids=gt_ids, trk_ids=trk_ids, matched_detection_id_dict=matched_detection_id_dict, learnable_R_dict=learnable_R_dict, track_P=track_P)
  


