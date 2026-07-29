import cv2
import numpy as np
import os 
import re

def load_images_sorted(folder_path):
    def extract_ev(filename):
        match = re.search(r'-?\d+', filename)
        return int(match.group()) if match else 0

    files = os.listdir(folder_path)
    files = sorted(files, key=extract_ev)

    images = []

    for f in files:
        path = os.path.join(folder_path, f)
        img = cv2.imread(path)

        if img is None:
            raise ValueError(f"Cannot load image: {path}")

        img = img.astype(np.float32) / 255.0
        images.append(img)

    return images, files


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


#task 1 



# =========================================
# COLOR CONFIGURATION
# =========================================
COLOR_RANGES = {

    "red": {
        "lower1": np.array([0, 120, 70]),
        "upper1": np.array([10, 255, 255]),

        "lower2": np.array([160, 120, 70]),
        "upper2": np.array([180, 255, 255])
    },

    "yellow": {
        "lower": np.array([15, 60, 60]),
        "upper": np.array([45, 255, 255])
    }
}


# =========================================
# COLOR MASK MODULE
# =========================================
def get_color_mask(hsv, image, color):

    if color not in COLOR_RANGES:
        raise ValueError(f"Unsupported color: {color}")

    # RED MASK
    if color == "red":

        ranges = COLOR_RANGES["red"]

        mask1 = cv2.inRange(
            hsv,
            ranges["lower1"],
            ranges["upper1"]
        )

        mask2 = cv2.inRange(
            hsv,
            ranges["lower2"],
            ranges["upper2"]
        )

        mask = cv2.add(mask1, mask2)

    # YELLOW MASK
    elif color == "yellow":

        ranges = COLOR_RANGES["yellow"]

        hsv_mask = cv2.inRange(
            hsv,
            ranges["lower"],
            ranges["upper"]
        )

        b, g, r = cv2.split(image)

        bgr_mask = np.logical_and(g > 120, r > 120)
        bgr_mask = (bgr_mask.astype(np.uint8)) * 255

        mask = cv2.bitwise_and(hsv_mask, bgr_mask)

    # MASK CLEANING
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask = cv2.medianBlur(mask, 5)

    # SOFT EDGE BLENDING
    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    return mask


# =========================================
# SHARPEN MODULE
# =========================================
def apply_sharpen(image, strength=1.5):

    blur = cv2.GaussianBlur(image, (9, 9), 0)

    sharpened = cv2.addWeighted(
        image,
        strength,
        blur,
        -(strength - 1),
        0
    )

    return sharpened


# =========================================
# BLUR MODULE
# =========================================
def apply_blur(image, ksize=(21, 21)):

    return cv2.GaussianBlur(image, ksize, 0)


# =========================================
# MAIN PIPELINE
# =========================================
def selective_enhancement(
    image,
    color="red",
    sharpen_strength=1.5,
    blur_kernel=(21, 21),
    debug=False
):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Generate mask
    mask = get_color_mask(hsv, image, color)

    # Validate detection
    if cv2.countNonZero(mask) == 0:
        raise ValueError(
            f"No detectable {color} object found."
        )

    inverse_mask = cv2.bitwise_not(mask)

    # Apply effects
    sharpened = apply_sharpen(
        image,
        strength=sharpen_strength
    )

    blurred = apply_blur(
        image,
        ksize=blur_kernel
    )

    # Extract object/background
    object_part = cv2.bitwise_and(
        sharpened,
        sharpened,
        mask=mask
    )

    background_part = cv2.bitwise_and(
        blurred,
        blurred,
        mask=inverse_mask
    )

    # Combine final image
    final = cv2.add(
        object_part,
        background_part
    )

    if debug:
        return final, mask

    return final


# task 2 
# =========================================
# PIPELINE 1
# CLAHE + Unsharp Mask
# Balanced Enhancement
# =========================================
def pipeline_clahe_unsharp(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # CLAHE contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Unsharp masking
    blur = cv2.GaussianBlur(enhanced, (7, 7), 0)

    sharp = cv2.addWeighted(
        enhanced,
        1.6,
        blur,
        -0.6,
        0
    )

    return sharp


# =========================================
# PIPELINE 2
# Frequency Domain Enhancement
# =========================================
def pipeline_frequency(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Fourier Transform
    f = np.fft.fft2(gray)

    # Shift frequencies
    fshift = np.fft.fftshift(f)

    rows, cols = gray.shape

    crow, ccol = rows // 2, cols // 2

    # High-pass mask
    mask = np.ones((rows, cols), np.float32)

    # Larger radius keeps more image information
    radius = 80

    # Partial suppression of low frequencies
    cv2.circle(mask, (ccol, crow), radius, 0.3, -1)

    # Apply mask
    fshift = fshift * mask

    # Inverse transform
    ishift = np.fft.ifftshift(fshift)

    img_back = np.fft.ifft2(ishift)

    img_back = np.abs(img_back)

    # Normalize
    img_back = cv2.normalize(
        img_back,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    img_back = cv2.convertScaleAbs(img_back)

    return img_back


# =========================================
# PIPELINE 3
# Gaussian + Sobel Enhancement
# =========================================
def pipeline_sobel(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Noise reduction
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sobel gradients
    sobelx = cv2.Sobel(
        smooth,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobely = cv2.Sobel(
        smooth,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    # Gradient magnitude
    sobel = cv2.magnitude(sobelx, sobely)

    sobel = cv2.convertScaleAbs(sobel)

    # Combine image + edges
    enhanced = cv2.addWeighted(
        smooth,
        1.0,
        sobel,
        0.7,
        0
    )

    return enhanced


# =========================================
# RUN ALL PIPELINES
# =========================================
def run_all_pipelines(image):

    p1 = pipeline_clahe_unsharp(image)

    p2 = pipeline_frequency(image)

    p3 = pipeline_sobel(image)

    return p1, p2, p3

#task 3 

def analyze_image(image):


    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    mean_brightness = float(np.mean(gray))
    std_dev = float(np.std(gray))
    contrast_range = float(np.max(gray) - np.min(gray))
    
    return {
        "mean_brightness": mean_brightness,
        "std_dev": std_dev,
        "contrast_range": contrast_range
    }


def gamma_correction(image, gamma):
    # gamma < 1 brightens, gamma > 1 darkens
    # formula: output = (input/255)^gamma * 255
    
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ], dtype=np.uint8)
    
    return cv2.LUT(image, table)


def apply_clahe(image, clip_limit=2.0, tile_size=(8, 8)):
    

    if len(image.shape) == 2:
        # Grayscale image — apply directly
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        return clahe.apply(image)
    
    # Color image — work in LAB space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_enhanced = clahe.apply(l_channel)
    
    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
#task 4 

# =========================
# REMOVE LARGE BACKGROUND NOISE
# =========================
def remove_background(gray):
    # smaller kernel (25 vs 51) — less distortion on the image
    background = cv2.medianBlur(gray, 25)
    
    normalized = cv2.divide(gray, background, scale=255)
    
    # gentle smoothing after normalization
    normalized = cv2.GaussianBlur(normalized, (3, 3), 0)
    
    return normalized


# =========================
# ENHANCE TEXT
# =========================
def enhance_text(gray):
    # moved before denoise — enhance contrast on clean signal first
    # clipLimit lowered (2.0 vs 3.0) — less aggressive, does not amplify noise
    # tileGridSize larger (16,16 vs 8,8) — smoother enhancement across document
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(16, 16)
    )
    return clahe.apply(gray)


# =========================
# DENOISE
# =========================
def denoise(gray):

    # Estimate noise level
    noise_level = np.std(gray)

    # LIGHT CLEANING
    if noise_level < 55:

        denoised = cv2.fastNlMeansDenoising(
            gray,
            None,
            5,
            7,
            21
        )

    # HEAVY CLEANING
    else:

        median = cv2.medianBlur(gray, 3)

        denoised = cv2.fastNlMeansDenoising(
            median,
            None,
            12,
            7,
            21
        )

    return denoised


# =========================
# BINARIZATION
# =========================
def threshold_image(gray):

    noise_level = np.std(gray)

    # LIGHT DOCUMENTS
    if noise_level < 55:

        thresh = cv2.adaptiveThreshold(
          gray,
          255,
          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
          cv2.THRESH_BINARY,
          61,
          20    # back to 20, 30 was too aggressive
)


    # HEAVY NOISY DOCUMENTS
    else:

        thresh = cv2.adaptiveThreshold(
           gray,
           255,
           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
           cv2.THRESH_BINARY,
            61,
            30    # was 25, higher = whiter background
        )

    return thresh

# =========================
# REMOVE SMALL DOTS
# =========================
def remove_small_noise(binary):

    inverted = 255 - binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        inverted,
        connectivity=8
    )

    cleaned = np.zeros_like(inverted)

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        width = stats[i, cv2.CC_STAT_WIDTH]

        height = stats[i, cv2.CC_STAT_HEIGHT]

        # keep actual letters
        if area > 15 or (width > 2 and height > 2):
            cleaned[labels == i] = 255

    # VERY LIGHT morphology only
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        kernel
    )
    final = 255 - cleaned
    return final

    


# =========================
# FULL PIPELINE
# =========================
def process_document(image_path):

    original = cv2.imread(image_path)

    if original is None:
        raise Exception("Image failed to load")

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    background_removed = remove_background(gray)

    # enhance moved before denoise — CLAHE works better on clean signal
    enhanced = enhance_text(background_removed)

    # denoise moved after enhance — removes noise after contrast is boosted
    denoised = denoise(enhanced)

    thresholded = threshold_image(denoised)

    cleaned = remove_small_noise(thresholded)

    return {
        "original": original,
        "gray": gray,
        "background_removed": background_removed,
        "enhanced": enhanced,
        "denoised": denoised,
        "thresholded": thresholded,
        "cleaned": cleaned
    }
#task 5 
#detection of the features 
# detect the keypoints and finger print across the whole image without any mask 
def detect_features(img):
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(img, None)
    return kp, des


def match_features(d1, d2, ratio=0.75):
    # compare every d1 aganist every d2
    bf = cv2.BFMatcher()
    #for each kp find the 2 closest matches 
    matches = bf.knnMatch(d1, d2, k=2)
      # find the best 2 matches and choose according to the ratio for img1 
    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)

    good = sorted(good, key=lambda x: x.distance)
    return good[:250]


# extract the actual pixel coordinates then find the transformation matrix to see the combinations of the image and keep what is best fit 

def compute_homography(kp1, kp2, matches):
    if len(matches) < 8:
        raise ValueError("Not enough matches")
   
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 3.0)

    if H is None:
        raise ValueError("Homography failed")

    H /= H[2, 2]

    inliers = [m for i, m in enumerate(matches) if mask[i]]
    print(f"Inliers: {len(inliers)} / {len(matches)}")

    return H, inliers


#LAB spearates brightness from color to adjust the brightnes without touching the colors
def match_exposure(img1, img2):
    lab1 = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
    lab2 = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)

    l1 = np.mean(lab1[:, :, 0])
    l2 = np.mean(lab2[:, :, 0])

    scale = np.clip(l1 / (l2 + 1e-6), 0.7, 1.3)
    img2 = cv2.convertScaleAbs(img2, alpha=scale, beta=0)

    return img2




def warp_and_stitch(img1, img2, H):

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # corners of img2 after warp
    corners2 = np.float32([
        [0, 0], [w2, 0], [w2, h2], [0, h2]
    ]).reshape(-1, 1, 2)

    warped_corners2 = cv2.perspectiveTransform(corners2, H)

    # corners of img1
    corners1 = np.float32([
        [0, 0], [w1, 0], [w1, h1], [0, h1]
    ]).reshape(-1, 1, 2)

    all_corners = np.vstack((corners1, warped_corners2))

    # bounding box that contains both images 
    x_min, y_min = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

    # adding extra 30% so the images would not be cut (personal experience)
    width = x_max - x_min
    height = y_max - y_min

    pad_x = int(0.3 * width)   
    pad_y = int(0.3 * height)

    x_min -= pad_x
    y_min -= pad_y
    x_max += pad_x
    y_max += pad_y

    W = x_max - x_min
    Hh = y_max - y_min

    # shifts the beginning of the matrix to be 0
    T = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0, 1]
    ], dtype=np.float32)

    # combines translation and homography into one transformation
    warped2 = cv2.warpPerspective(img2, T @ H, (W, Hh))

    canvas = np.zeros((Hh, W, 3), dtype=np.uint8)
    canvas[-y_min:-y_min+h1, -x_min:-x_min+w1] = img1

    return canvas, warped2




def blend_images(base, warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
     #binary mask 
    mask = (gray > 0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    #kepps the value between 0 and 1
    mask = np.clip(mask, 0, 1)
    #bgr
    mask = cv2.merge([mask, mask, mask])

    result = base * (1 - mask) + warped * mask
    return result.astype(np.uint8)




def crop_black(image, threshold=10):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    #average brightness in each row and a threshold 
    row_means = np.mean(gray, axis=1)
    valid_rows = np.where(row_means > threshold)[0]
    
    # colums 
    col_means = np.mean(gray, axis=0)
    valid_cols = np.where(col_means > threshold)[0]
    
    if len(valid_rows) == 0 or len(valid_cols) == 0:
        return image
    # crop and remove 
    y_min, y_max = valid_rows[0], valid_rows[-1]
    x_min, x_max = valid_cols[0], valid_cols[-1]
    
    return image[y_min:y_max, x_min:x_max]

#task 6 
def detect_object(
    object_image,
    scene_image,
    kp1,
    kp2,
    good_matches
):

    src_pts = np.float32([
        kp1[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    dst_pts = np.float32([
        kp2[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        5.0
    )

    if H is None:
        raise Exception("Homography failed")

    h, w = object_image.shape[:2]

    corners = np.float32([
        [0, 0],
        [0, h - 1],
        [w - 1, h - 1],
        [w - 1, 0]
    ]).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(
        corners,
        H
    )

    detected = cv2.polylines(
        scene_image.copy(),
        [np.int32(projected)],
        True,
        (0, 255, 0),
        5
    )

    return detected, mask


def draw_matches(
    object_image,
    kp1,
    detected_image,
    kp2,
    good_matches,
    mask
):

    result = cv2.drawMatches(
        object_image,
        kp1,
        detected_image,
        kp2,
        good_matches,
        None,
        matchColor=(0, 255, 0),
        matchesMask=mask.ravel().tolist(),
        flags=2
    )

    return result


#task 7 
def auto_enhance(image, 
                 dark_threshold=85, 
                 bright_threshold=170, 
                 contrast_threshold=50):

    metrics = analyze_image(image)
    mean = metrics["mean_brightness"]
    std  = metrics["std_dev"]
    
    enhanced = image.copy()
    diagnosis_parts = []

    if mean < dark_threshold:
        # Step 1: CLAHE first to bring out hidden detail
        enhanced = apply_clahe(enhanced, clip_limit=3.0)
        
        # Step 2: Then gamma to brighten overall
        gamma = np.interp(mean, [0, dark_threshold], [0.15, 0.6])
        enhanced = gamma_correction(enhanced, gamma)
        diagnosis_parts.append(f"Dark (mean={mean:.1f}) → CLAHE then gamma={gamma:.2f}")

    elif mean > bright_threshold:
        gamma = np.interp(mean, [bright_threshold, 255], [1.8, 3.0])
        enhanced = gamma_correction(enhanced, gamma)
        diagnosis_parts.append(f"Bright (mean={mean:.1f}) → gamma={gamma:.2f}")
        
        # After darkening, fix contrast if still needed
        new_std = float(np.std(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)))
        if new_std < contrast_threshold:
            enhanced = apply_clahe(enhanced)
            diagnosis_parts.append(f"Low contrast (std={std:.1f}) → CLAHE applied")

    else:
        # Normal brightness — only check contrast
        if std < contrast_threshold:
            enhanced = apply_clahe(enhanced)
            diagnosis_parts.append(f"Low contrast (std={std:.1f}) → CLAHE applied")

    if not diagnosis_parts:
        diagnosis_parts.append(f"Image OK (mean={mean:.1f}, std={std:.1f}) → no change")

    diagnosis = " | ".join(diagnosis_parts)
    return enhanced, diagnosis

# TASK 7 — Depth Map Functions

def preprocess_stereo(left_img, right_img):

    # Convert to grayscale
    if len(left_img.shape) == 3:
        left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    else:
        left_gray = left_img.copy()
        
    if len(right_img.shape) == 3:
        right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
    else:
        right_gray = right_img.copy()
    
    # Resize right to match left if needed
    if left_gray.shape != right_gray.shape:
        right_gray = cv2.resize(right_gray, 
                                (left_gray.shape[1], left_gray.shape[0]))
    
    # Mild blur to reduce noise
    left_gray  = cv2.GaussianBlur(left_gray,  (5, 5), 0)
    right_gray = cv2.GaussianBlur(right_gray, (5, 5), 0)
    
    return left_gray, right_gray


def compute_disparity(left_gray, right_gray):
    
    # Resize to smaller size for better matching quality
    scale = 0.4
    h, w = left_gray.shape[:2]
    new_w = int(w * scale)
    new_h = int(h * scale)
    left_small  = cv2.resize(left_gray,  (new_w, new_h))
    right_small = cv2.resize(right_gray, (new_w, new_h))

    num_disparities = 16 * 8   # = 128 pixels search range
    block_size = 5             # smaller block = more detail

    sgbm = cv2.StereoSGBM_create(
        minDisparity      = 0,
        numDisparities    = num_disparities,
        blockSize         = block_size,
        P1                = 8  * 3 * block_size ** 2,
        P2                = 32 * 3 * block_size ** 2,
        disp12MaxDiff     = 1,
        uniquenessRatio   = 15,
        speckleWindowSize = 200,
        speckleRange      = 2,
        mode = cv2.StereoSGBM_MODE_SGBM_3WAY
    )

    disparity_raw = sgbm.compute(left_small, right_small)
    disparity = disparity_raw.astype(np.float32) / 16.0

    return disparity

def postprocess_disparity(disparity):
   
    # Remove invalid (negative) values
    disparity = np.clip(disparity, 0, disparity.max())
    
    # Median filter to remove noise speckles
    disparity_uint8 = cv2.normalize(
        disparity, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    
    disparity_filtered = cv2.medianBlur(disparity_uint8, 5)
    
    return disparity_filtered


def colorize_depth(disparity_uint8):
   
    colored = cv2.applyColorMap(disparity_uint8, cv2.COLORMAP_MAGMA)
    return colored



#task 8 
def weight(pixel_normalized):
    return np.exp(-4 * (pixel_normalized - 0.5) ** 2) #quality score of each pixel 

def merge_hdr(images, exposures):
    images_float = []
    #only divide the image if it needs to if it is unit8
    for img in images:
        if img.max() > 1.0:  
            #normalize
            img = img.astype(np.float32) / 255.0
        images_float.append(img.astype(np.float32))

    hdr = np.zeros_like(images_float[0], dtype=np.float32)
    weight_sum = np.zeros_like(images_float[0], dtype=np.float32)

    for img, t in zip(images_float, exposures):
        #pixels that is near 0.5 gets highest waight , the rest low weight
        w = np.exp(-4 * (img - 0.5) ** 2)
        #convert to log 
        radiance = np.log(img + 1e-6) - np.log(t + 1e-6)
        #convert back to match the real sece
        radiance = np.exp(radiance)
        hdr += w * radiance
        weight_sum += w

    hdr = hdr / (weight_sum + 1e-8)
    return hdr

#converts HDR to a viewable image 
def tone_map(hdr, gamma=1.8):

    # keeps details in highlights
    ldr = hdr / (1.0 + hdr)

    # normalize 
    ldr = (ldr - ldr.min()) / (ldr.max() - ldr.min() + 1e-8)

    #brightness correction (lift shadows slightly )
    ldr = ldr ** 0.92
    # contrasts shaping 
    ldr = (ldr - 0.5) * 1.15 + 0.5
    ldr = np.clip(ldr, 0, 1)

    # gamma correction 
    ldr = np.power(ldr, 1.0 / gamma)

    return ldr

