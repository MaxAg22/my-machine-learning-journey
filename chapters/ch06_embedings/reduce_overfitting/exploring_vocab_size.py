from collections import OrderedDict

newlist = OrderedDict(sorted(wc.items(), key=lambda t: t[1], reverse=True))
print(newlist)

# matplot lib
xs = []
ys = []
curr_x = 1
for item in newlist:
    xs.append(curr_x)
    curr_x = curr_x + 1
    ys.append(newlist[item])
plt.plot(xs, ys)
plt.show()

# zoom
plt.plot(xs, ys)
plt.axis([300, 10000, 0, 100])
plt.show()

# Acá se observa que el %80 de las palabras se repiten no más de 20 veces. Por lo tanto reducir el vocab_size
# evita overfitting de aquellas menos frecuentes.
