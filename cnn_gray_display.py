from PIL import Image
import numpy as np


img = Image.open("digit_28X28.png")

img.convert("L")
img.resize((28,28))

pixcels = np.array(img)
print("Image size :",pixcels.shape)

print("pixcel Values : ")
print(pixcels)


# 0         Pure Black
# 255       Pure White
# 50        Dark Gray
# 120       Medium Gray       
# 200       Light Gray

