"""Download official MNIST before network-free experiments."""
from torchvision.datasets import MNIST
if __name__=='__main__':
    for train in (True,False):
        d=MNIST('data',train=train,download=True)
        print('MNIST',train,len(d))
