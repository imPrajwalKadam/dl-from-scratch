from PIL import Image
import numpy as np


img = Image.open("color.png")

img.resize((28,28))

pixcels = np.array(img)

print("Image Information")

print("Image Shape :",pixcels.shape)
print("Height : ",pixcels.shape[0],"Rows")
print("Width : ",pixcels.shape[1],"Columns")
print("Channels : ",pixcels.shape[2],"(RGB)")


total = pixcels.shape[0] * pixcels.shape[1] * pixcels.shape[2]

print("Total Pixcels :" ,total)

print("Singel Pixel Mining")
r = pixcels[10][10][0]
g = pixcels[10][10][1]
b = pixcels[10][10][2]

print("Pixcel details of 10,10 pixel is :")
print("Red : ",r)
print("Green :",g)
print("Blue : ",b)