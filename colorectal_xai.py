import tensorflow as tf
import numpy as np
import XaiTools as xt
import tensorflow_datasets as tfds
from keras.models import load_model
from datetime import datetime
import os

os.environ["PYTHONHASHSEED"] = str(42)
tf.random.set_seed(42)

#dataset
ds_train = tfds.load("colorectal_histology", split="train[:80%]", as_supervised=True)
ds_test  = tfds.load("colorectal_histology", split="train[80%:]", as_supervised=True)

X_train, y_train = [], []  #4000
for img, label in tfds.as_numpy(ds_train):
    img_resized = tf.image.resize(img, [150,150]).numpy()
    X_train.append(img_resized)
    y_train.append(label)

X_train = np.array(X_train, dtype=np.float32) / 255.0 
y_train = np.array(y_train)


X_test, y_test = [], []  #1000
for img, label in tfds.as_numpy(ds_test):
    img_resized = tf.image.resize(img, [150,150]).numpy()
    X_test.append(img_resized)
    y_test.append(label)

X_test = np.array(X_test, dtype=np.float32) / 255.0
y_test = np.array(y_test)

labels = [
    "Epitelio tumorale", "Stroma semplice", "Stroma complesso", "Cellule immunitarie",
    "Detriti cellulari", "Ghiandole mucosali", "Tessuto adiposo", "Sfondo"
]

#model

inputs = tf.keras.Input(shape=(150, 150, 3))
x = tf.keras.layers.Conv2D(16,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(3e-4))(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(16,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(3e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((3,3))(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Conv2D(32,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(3e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(32,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(3e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.4)(x)

x = tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(3e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.5)(x)
gap = tf.keras.layers.GlobalAveragePooling2D()(x)
outputs = tf.keras.layers.Dense(10, activation='softmax')(gap)

conv_model_colorectal = tf.keras.Model(inputs=inputs, outputs=outputs)

conv_model_colorectal.summary()


optimizer_conv = tf.keras.optimizers.Adam()
optimizer_loss = tf.keras.losses.SparseCategoricalCrossentropy()
conv_model_colorectal.compile(optimizer=optimizer_conv, loss=optimizer_loss, metrics=['accuracy'])
print("\nmodello convoluzionale:\n")
history_conv = conv_model_colorectal.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=1)

conv_model_colorectal.evaluate(X_test, y_test)

#conv_model_colorectal=load_model("modelli/conv_model_colorectal.keras")

#conv_model_colorectal.save("modelli/conv_model_colorectal.keras")

#xai
start=datetime.now()
results_colorectal = xt.evaluate_xai_methods(X_test[-20:], conv_model_colorectal, X_train[:100] , verbose=2) #3 img 40 min
end=datetime.now()
print(end-start)

xt.plot_results_table(results_colorectal)

results_scaled = xt.scale_results(results_colorectal)
xt.plot_results_bar(results_scaled)
xt.plot_results_radar(results_scaled)


indice = 21 #20 epitelio tumorale
img = X_test[indice]
pred = conv_model_colorectal.predict(np.reshape(img,(1, 150, 150, 3)), verbose=0)
class_ind = np.argmax(pred[0])

xt.plot_xai_curve2(img, conv_model_colorectal, X_train[:50])

print("pred:", labels[class_ind])



heatmap_cam=xt.cam(img, conv_model_colorectal)
xt.plot_heatmap(img, heatmap_cam, "CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice])]))

heatmap_grad_cam=xt.grad_cam(img, conv_model_colorectal)
xt.plot_heatmap(img, heatmap_grad_cam, "GRAD_CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice])]))

(heatmap_lime, superpixel_weights, segments) = xt.lime(img, conv_model_colorectal)
xt.plot_heatmap(img, heatmap_lime, "LIME   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice])]), signed=True)

heatmap_shap = xt.shap_map(img, conv_model_colorectal, background=X_train[:50])
xt.plot_heatmap(img, heatmap_shap, "SHAP   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice])]))
