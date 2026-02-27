import tensorflow as tf
import numpy as np
import XaiTools as xt
from keras.datasets import cifar10
from keras.models import load_model
from datetime import datetime
import os

os.environ["PYTHONHASHSEED"] = str(42)
tf.random.set_seed(42)

#dataset 
(X_train, y_train), (X_test, y_test) = cifar10.load_data() #50000, 10000

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

X_train /= 255
X_test /= 255

labels = {
    0: "airplane",
    1: "automobile",
    2: "bird",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "frog",
    7: "horse",
    8: "ship",
    9: "truck"
}


#model

inputs = tf.keras.Input(shape=(32, 32, 3))

x = tf.keras.layers.Conv2D(32,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(32,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.2)(x)

x = tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Conv2D(128,(3,3),padding='same',activation='relu',
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D((2,2))(x)
x = tf.keras.layers.Dropout(0.4)(x)
gap = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
outputs = tf.keras.layers.Dense(10, activation='softmax', name="predictions")(gap)
conv_model_cifar10 = tf.keras.Model(inputs=inputs, outputs=outputs)

conv_model_cifar10.summary()

optimizer_conv = tf.keras.optimizers.Adam()
optimizer_loss = tf.keras.losses.SparseCategoricalCrossentropy()
conv_model_cifar10.compile(optimizer=optimizer_conv, loss=optimizer_loss, metrics=['accuracy'])
print("\nmodello convoluzionale:\n")
history_conv = conv_model_cifar10.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=1)

conv_model_cifar10.evaluate(X_test, y_test)

#conv_model_cifar10.save("modelli/conv_model_cifar10.keras")

#xai

#import XaiTools as xt
start=datetime.now()
results_cifar10 = xt.evaluate_xai_methods(X_test[-20:], conv_model_cifar10, X_train[:100] , verbose=2) #3 img 13 min
end=datetime.now()
print(end-start)

xt.plot_results_table(results_cifar10)

results_scaled = xt.scale_results(results_cifar10)
xt.plot_results_bar(results_scaled)
xt.plot_results_radar(results_scaled)


indice = 43  # 43 frog 198 cavallo nero
img = X_test[indice]
pred = conv_model_cifar10.predict(np.reshape(img,(1, 32, 32, 3)), verbose=0)
class_ind = np.argmax(pred[0])

#curves=xt.plot_xai_curve2(img, conv_model_cifar10, X_train[:50], metrics=["Deletion"], methods=["CAM"])

#del=xt.plot_xai_deletion_masks(img, conv_model_cifar10, X_train[:50])
#ins=xt.plot_xai_insertion_masks(img, conv_model_cifar10, X_train[:50])

print("pred:", labels[class_ind])


heatmap_cam=xt.cam(img, conv_model_cifar10)
xt.plot_heatmap(img, heatmap_cam, "cifar10 CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))

heatmap_grad_cam=xt.grad_cam(img, conv_model_cifar10)
xt.plot_heatmap(img, heatmap_grad_cam, "cifar10 GRAD_CAM   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))

(heatmap_lime, superpixel_weights, segments) = xt.lime(img, conv_model_cifar10)
xt.plot_heatmap(img, heatmap_lime, "cifar10 LIME   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]), signed=True)

heatmap_shap = xt.shap_map(img, conv_model_cifar10, background=X_train[:100])
xt.plot_heatmap(img, heatmap_shap, "cifar10 SHAP   pred: %s   label: %s" %(labels[class_ind], labels[int(y_test[indice][0])]))





"""
del_cam, del_scores_cam = xt.deletion_metric(img, heatmap_cam, conv_model, class_idx=class_ind, verbose=0)
del_gcam, del_scores_gcam = xt.deletion_metric(img, heatmap_grad_cam, conv_model, class_idx=class_ind, verbose=0)
del_lime, del_scores_lime = xt.deletion_metric(img, heatmap_lime, conv_model, class_idx=class_ind, verbose=0)
del_shap, del_scores_shap = xt.deletion_metric(img, heatmap_shap, conv_model, class_idx=class_ind, verbose=0)

corr_auc, corr_curve = xt.randomization_test(img, conv_model, heatmap_grad_cam, xt.grad_cam, mode="independent")

import matplotlib.pyplot as plt
plt.plot(del_scores_cam)
plt.xlabel("Fraction of pixels removed")
plt.ylabel("Class confidence")
plt.title("Deletion curve shap auc = "+f"{del_shap:.3f}")
plt.grid(True)
plt.show()




fig, axes = plt.subplots(5, 5, figsize=(8,8))
axes = axes.flatten()

for i in range(25):
    ax = axes[i]
    ax.axis("off")

    img = X_test[200+i]
    ax.imshow(img)

plt.tight_layout()
plt.show()
"""





    