import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()


x_train, x_test = x_train / 255.0, x_test / 255.0

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

data = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.5,
    width_shift_range=0.1,
    height_shift_range=0.1
)
data.fit(x_train)


mod = models.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(64, activation=tf.keras.layers.LeakyReLU(alpha=0.5)),
    layers.Dense(10, activation='softmax')
])


mod.compile(optimizer='rmsprop',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

mod.fit(data.flow(x_train, y_train, batch_size=40), epochs=15)

loss, acc = mod.evaluate(x_test, y_test)
print(f"Test accuracy: {acc:.4f}")

prediction = mod.predict(x_test)

plt.imshow(x_test[0].reshape(28, 28), cmap='gray')
plt.title(f"Prediction: {prediction[0].argmax()}")
plt.axis('off')
plt.show()
