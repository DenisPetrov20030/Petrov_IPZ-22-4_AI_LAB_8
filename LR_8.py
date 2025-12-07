import numpy as np
import tensorflow.compat.v1 as tf
import matplotlib.pyplot as plt

tf.disable_v2_behavior() 

n_samples, batch_size, num_steps = 1000, 100, 20000 
display_step = 100 

X_data = np.random.uniform(1, 10, (n_samples, 1)).astype(np.float32)
y_data = 2 * X_data + 1 + np.random.normal(0, 2, (n_samples, 1)).astype(np.float32)

x = tf.placeholder(tf.float32, shape=(batch_size, 1))
y = tf.placeholder(tf.float32, shape=(batch_size, 1))

with tf.variable_scope('linear-regression'):
    k = tf.Variable(tf.random_normal((1, 1)), name='slope')
    b = tf.Variable(tf.zeros((1,)), name='bias')
    
    y_pred = tf.matmul(x, k) + b
    loss = tf.reduce_sum((y - y_pred) ** 2)

optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.0001).minimize(loss)

loss_history = []
k_history = []
b_history = []

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    
    print("Початок навчання...")
    
    for i in range(num_steps):
        indices = np.random.choice(n_samples, batch_size)
        X_batch, y_batch = X_data[indices], y_data[indices]
        
        loss_val, k_val, b_val, _ = sess.run([loss, k, b, optimizer],
                                            feed_dict={x: X_batch, y: y_batch})
        
        loss_history.append(loss_val)
        k_history.append(k_val[0][0])
        b_history.append(b_val[0])
        
        if (i + 1) % display_step == 0:
            print(f'Епоха {i+1}: {loss_val:.8f}, k={k_val[0][0]:.4f}, b={b_val[0]:.4f}')
    
    final_k = k_val[0][0]
    final_b = b_val[0]
    print(f"Навчання завершено. Фінальні значення: k={final_k:.4f}, b={final_b:.4f}")

# 2. Побудова графіків

epochs = range(1, num_steps + 1)

plt.figure(figsize=(15, 5))

# Графік 1: Зміна функції втрат (Loss)
plt.subplot(1, 3, 1)
plt.plot(epochs, loss_history)
plt.title('Зміна функції втрат (Loss)')
plt.xlabel('Епоха')
plt.ylabel('Loss (Сума квадратів відхилень)')
plt.grid(True)

# Графік 2: Зміна коефіцієнта k (Slope)
plt.subplot(1, 3, 2)
plt.plot(epochs, k_history)
plt.axhline(y=2.0, color='r', linestyle='--', label='Істинне k=2')
plt.title('Зміна коефіцієнта k')
plt.xlabel('Епоха')
plt.ylabel('k (Нахил)')
plt.legend()
plt.grid(True)

# Графік 3: Зміна коефіцієнта b (Bias)
plt.subplot(1, 3, 3)
plt.plot(epochs, b_history)
plt.axhline(y=1.0, color='r', linestyle='--', label='Істинне b=1')
plt.title('Зміна коефіцієнта b')
plt.xlabel('Епоха')
plt.ylabel('b (Зміщення)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# 3. Графік регресійної прямої та вихідних даних

plt.figure(figsize=(8, 6))

plt.scatter(X_data, y_data, label='Вихідні дані $y=2x+1+\epsilon$', alpha=0.5)

X_line = np.linspace(X_data.min(), X_data.max(), 100).reshape(-1, 1)
y_line_pred = final_k * X_line + final_b
plt.plot(X_line, y_line_pred, color='red', linewidth=3, label=f'Лінійна регресія: $y={final_k:.2f}x + {final_b:.2f}$')

y_true = 2 * X_line + 1
plt.plot(X_line, y_true, color='green', linestyle='--', linewidth=2, label='Істинна функція: $y=2x+1$')

plt.title('Лінійна регресія: Порівняння')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.show()