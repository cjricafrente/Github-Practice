import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# ---- SETTINGS ----
SQUARES_X = 5            # chessboard squares along X
SQUARES_Y = 7            # chessboard squares along Y
SQUARE_SIZE_MM = 30.0    # each square = 30 mm
MARKER_FRAC = 0.7        # ArUco marker size fraction
DICT_NAME = cv2.aruco.DICT_4X4_50
OUT_PDF = "charuco_5x7_30mm.pdf"
# ------------------

# Build ChArUco board (geometry in "arbitrary units")
dictionary = cv2.aruco.getPredefinedDictionary(DICT_NAME)
board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    1.0,  # unit square size
    MARKER_FRAC,
    dictionary
)

# Render at high resolution
img_px = 1000
board_w = SQUARES_X * img_px
board_h = SQUARES_Y * img_px
img = board.generateImage((board_w, board_h))

# Convert mm to points (1 point = 1/72 inch = 25.4/72 mm)
def mm_to_points(mm):
    return mm * 72.0 / 25.4

# Physical size of the board in points
board_w_pt = mm_to_points(SQUARES_X * SQUARE_SIZE_MM)
board_h_pt = mm_to_points(SQUARES_Y * SQUARE_SIZE_MM)

# Save to PDF with ReportLab
c = canvas.Canvas(OUT_PDF, pagesize=letter)
page_w, page_h = letter

# Center the board on the page
x0 = (page_w - board_w_pt) / 2.0
y0 = (page_h - board_h_pt) / 2.0

# Write image as temporary PNG
tmp_file = "tmp_charuco.png"
cv2.imwrite(tmp_file, img)

# Draw on PDF (scaled to exact mm size)
c.drawImage(tmp_file, x0, y0, board_w_pt, board_h_pt)
c.setFont("Helvetica", 8)
c.drawString(50, 30, f"ChArUco {SQUARES_X}x{SQUARES_Y} | square={SQUARE_SIZE_MM} mm")
c.showPage()
c.save()

print(f"Saved: {OUT_PDF}")
print("Open in Adobe/Edge → Print → select 'Actual size'.")
print("After printing, verify with a ruler: each square = 30 mm.")
