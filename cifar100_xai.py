import tensorflow as tf
import numpy as np
import XaiTools as xt
from keras.datasets import cifar100
from keras.models import load_model
from datetime import datetime
import os

os.environ["PYTHONHASHSEED"] = str(42)
tf.random.set_seed(42)

(X_train, y_train), (X_test, y_test) = cifar100.load_data()
"""
X_train = X_train[:10000] #50000
X_test = X_test[:1000]    #10000
y_train = y_train[:10000]
y_test = y_test[:1000]
"""
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

X_train /= 255
X_test /= 255

labels = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "computer_keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
]



#model

inputs = tf.keras.Input(shape=(32, 32, 3))

x = tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Conv2D(128,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(128,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.4)(x)

x = tf.keras.layers.Conv2D(256,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.5)(x)
gap = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
outputs = tf.keras.layers.Dense(100, activation='softmax', name="predictions")(gap)
conv_model_cifar100 = tf.keras.Model(inputs=inputs, outputs=outputs)

#conv_model_cifar100.summary()

optimizer_conv = tf.keras.optimizers.Adam()
optimizer_loss = tf.keras.losses.SparseCategoricalCrossentropy()
conv_model_cifar100.compile(optimizer=optimizer_conv, loss=optimizer_loss, metrics=['accuracy'])
print("\nmodello convoluzionale:\n")
history_conv = conv_model_cifar100.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

conv_model_cifar100.evaluate(X_test, y_test)

#conv_model_cifar100.save("modelli/conv_model_cifar100.keras")

#conv_model_cifar100=load_model("modelli/conv_model_cifar100.keras")

#xai

start=datetime.now()
results_cifar100 = xt.evaluate_xai_methods(X_test[-20:], conv_model_cifar100, X_train[:100] , verbose=2) #3 img 1 ora e 40 minuti
end=datetime.now()
print(end-start)

xt.plot_results_table(results_cifar100)

results_scaled = xt.scale_results(results_cifar100)
xt.plot_results_bar(results_scaled)
xt.plot_results_radar(results_scaled)


indice = 42
img = X_test[indice]
pred = conv_model_cifar100.predict(np.reshape(img,(1, 32, 32, 3)), verbose=0)
class_ind = np.argmax(pred[0])

xt.plot_xai_curve2(img, conv_model_cifar100, X_train[:50])

print("pred:", labels[class_ind])



heatmap_cam=xt.cam(img, conv_model_cifar100)
xt.plot_heatmap(img, heatmap_cam, "CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))

heatmap_grad_cam=xt.grad_cam(img, conv_model_cifar100)
xt.plot_heatmap(img, heatmap_grad_cam, "GRAD_CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))

(heatmap_lime, superpixel_weights, segments) = xt.lime(img, conv_model_cifar100)
xt.plot_heatmap(img, heatmap_lime, "LIME   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]), signed=True)

heatmap_shap = xt.shap_map(img, conv_model_cifar100, background=X_train[:50])
xt.plot_heatmap(img, heatmap_shap, "SHAP   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))
