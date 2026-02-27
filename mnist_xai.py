import tensorflow as tf
import numpy as np
import XaiTools as xt
from keras.datasets import mnist
from keras.models import load_model
from datetime import datetime
import os
from keras.utils import plot_model

os.environ["PYTHONHASHSEED"] = str(42)
tf.random.set_seed(42)

#dataset

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

X_train /= 255
X_test /= 255

X_train = np.expand_dims(X_train, axis=-1)
X_test  = np.expand_dims(X_test, axis=-1)


#model

inputs = tf.keras.Input(shape=(28, 28, 1))

x = tf.keras.layers.Conv2D(16,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(16,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.1)(x)

x = tf.keras.layers.Conv2D(32,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.2)(x)

gap = tf.keras.layers.GlobalAveragePooling2D()(x)
outputs = tf.keras.layers.Dense(10, activation='softmax')(gap)

conv_model_mnist = tf.keras.Model(inputs=inputs, outputs=outputs)

conv_model_mnist.summary()

optimizer_conv = tf.keras.optimizers.Adam()
optimizer_loss = tf.keras.losses.SparseCategoricalCrossentropy()
conv_model_mnist.compile(optimizer=optimizer_conv, loss=optimizer_loss, metrics=['accuracy'])
print("\nmodello convoluzionale:\n")
history_conv = conv_model_mnist.fit(X_train, y_train, epochs=25, batch_size=32, validation_split=0.2, verbose=1)

conv_model_mnist.evaluate(X_test, y_test)

plot_model(conv_model_mnist, to_file='model_mnist.png', show_shapes=True, show_layer_names=True)

#conv_model_mnist=load_model("modelli/conv_model_mnist.keras")

#conv_model_mnist.save("modelli/conv_model_mnist.keras")

#xai

start=datetime.now()
results_mnist = xt.evaluate_xai_methods(X_test[-20:], conv_model_mnist, X_train[:100] , verbose=2) #3 img 15 min
end=datetime.now()
print(end-start)

xt.plot_results_table(results_mnist)

results_scaled = xt.scale_results(results_mnist)
xt.plot_results_bar(results_scaled)
xt.plot_results_radar(results_scaled)


indice=42
img=X_test[indice]

pred = conv_model_mnist.predict(np.reshape(img,(1, 28, 28, 1)))
class_ind=np.argmax(pred[0])

xt.plot_xai_curve2(img, conv_model_mnist, X_train[:50])

print("pred:", class_ind)

heatmap_cam=xt.cam(img, conv_model_mnist)
xt.plot_heatmap(img, heatmap_cam, "CAM   pred: %i  label:%i" %(int(class_ind), int(y_test[indice])))

heatmap_grad_cam=xt.grad_cam(img, conv_model_mnist)
xt.plot_heatmap(img, heatmap_grad_cam, "GRAD_CAM   pred: %i   label:%i" %(int(class_ind), int(y_test[indice])))

(heatmap_lime, superpixel_weights, segments) = xt.lime(img, conv_model_mnist)
xt.plot_heatmap(img, heatmap_lime, "LIME   pred: %i    label:%i" %(int(class_ind), int(y_test[indice])))

heatmap_shap = xt.shap_map(img, conv_model_mnist, background=X_train[:50])
xt.plot_heatmap(img, heatmap_shap, "SHAP   pred: %i    label:%i" %(int(class_ind), int(y_test[indice])))

