import torch
import torchvision
import torchvision.transforms as transforms
import os

# Definir nombres de archivos para los datos
X_train_file = "X_train.pt"
y_train_file = "y_train.pt"
X_test_file = "X_test.pt"
y_test_file = "y_test.pt"

# Descargar MNIST y guardarlo en archivos .pt si no existen
if not all(os.path.exists(f) for f in [X_train_file, y_train_file, X_test_file, y_test_file]):
    print("Descargando MNIST y guardando como tensores...")
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())

    X_train = train_dataset.data.float() / 255.0  # Normalizar a [0,1]
    y_train = train_dataset.targets
    X_test = test_dataset.data.float() / 255.0
    y_test = test_dataset.targets

    torch.save(X_train, X_train_file)
    torch.save(y_train, y_train_file)
    torch.save(X_test, X_test_file)
    torch.save(y_test, y_test_file)
    print("Datos guardados en archivos .pt")
else:
    print("Los archivos .pt ya existen.")
