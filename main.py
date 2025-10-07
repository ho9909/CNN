import torch
import torchvision.datasets as dsets
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt


# struct is  [2, 5]
rows = 1
columns = 2

is_cuda = torch.cuda.is_available()
device = torch.device('cuda' if is_cuda else 'cpu')
print(device)
batch_size = 512

# Load the MNIST dataset
mnist_train = dsets.MNIST(root='MNIST_data/', train=True, transform=transforms.ToTensor(), download=True)

mnist_test = dsets.MNIST(root='MNIST_data/', train=False, transform=transforms.ToTensor(), download=True)

data_loader = torch.utils.data.DataLoader(dataset=mnist_train, batch_size=batch_size, shuffle=True, drop_last=True)
tf = transforms.ToPILImage()

test_image = mnist_train[0][0].unsqueeze(0)

def change(a, b, c):
    if b == 1:
        plt.subplot(1, 2, 1)
        con_img1 = a.detach().numpy()
        plt.imshow(con_img1[0, 1], cmap='gray')
        plt.axis("off")
        plt.subplot(1, 2, 2)
        plt.imshow(con_img1[0, 2], cmap='gray')
        plt.axis("off")
        plt.show()
        print(c[0])
        print(c[1])
    else:
        return 0

# Define the CNN model
class Net(nn.Module):
    def __init__(self):
        self.cnt = 1
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=0, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1)

        self.fc1 = nn.Linear(64*7*7, 645, bias=True)
        self.fc2 = nn.Linear(645, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        change(x, self.cnt, self.conv1.weight)
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        change(x, self.cnt, self.conv2.weight[0])
        #print('2 - 1', self.conv2.weight[0])
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        self.cnt += 1
        return x


model = Net()

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.5)

total_batch = len(data_loader)
print('total batch : {}'.format(total_batch))
#output = model(test_image)
# Train the model
for epoch in range(100):
    avg_cost = 0
    model.cnt = 1
    for batch_set, (data, target) in enumerate(data_loader):
        optimizer.zero_grad()
        output = model(data)

        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        avg_cost += loss

    avg_cost = avg_cost / total_batch
    print('[Epoch: {:>4}] cost = {:>.9}'.format(epoch + 1, avg_cost))

# Test the model

net = Net()


