import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()

# Enable all 4 streams at 640x480
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)

pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        
        # Pull each frame
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        ir_left_frame = frames.get_infrared_frame(1)
        ir_right_frame = frames.get_infrared_frame(2)

        if not depth_frame or not color_frame or not ir_left_frame or not ir_right_frame:
            continue

        # Convert to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
        ir_left = np.asanyarray(ir_left_frame.get_data())
        ir_right = np.asanyarray(ir_right_frame.get_data())
        print(color_image.shape)

        # Prepare for display: Depth needs a colormap, IR needs to be 3-channel to match Color
        depth_cm = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        ir_left_3c = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)
        ir_right_3c = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)

        # Stack them: Top row (Color, Depth), Bottom row (Left IR, Right IR)
        top_row = np.hstack((color_image, depth_cm))
        bottom_row = np.hstack((ir_left_3c, ir_right_3c))
        combined = np.vstack((top_row, bottom_row))

        cv2.imshow('D405: Color | Depth | Left IR | Right IR', combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()