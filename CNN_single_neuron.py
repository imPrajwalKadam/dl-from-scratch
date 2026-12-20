import tensorflow as tf

inputs = tf.constant([1.0,2.0,3.0])
weight = tf.constant([0.5,-0.2,0.8])

bias = tf.constant(0.1)

weighted_sum = tf.reduce_sum(inputs * weight)  +bias
print("Input ",inputs.numpy()) # 1.0,2.0,3.0
print("Weight ",weight.numpy()) # 0.5,-0.2,0.8
print("bias ",bias.numpy()) #0.1

print("eighted sum ",weighted_sum.numpy())
output = tf.sigmoid(weighted_sum) # 0.93
print("Output : ",output.numpy) 