import torch
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import random
import matplotlib.pyplot as plt
from torchvision.transforms.functional import to_pil_image

#set up device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    # transforms: resize image, convert to tensor, normalize values
    tf= transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5,0.5], [0.5,0.5,0.5])
    ])
    
    # Data loaders: load images from folders, shuffle only training data
    # training
    train_dl=DataLoader(
        datasets.ImageFolder('data/Training', tf),
        batch_size=32, shuffle=True, num_workers=4, pin_memory=(device.type == "cuda")
    )
    # testing. shuffle off
    test_dl=DataLoader(
        datasets.ImageFolder('data/Testing', tf),
        batch_size=32, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda")
    )
    
    # define model. 3 conv layers, flatten into 1D, fully connect 256 to 4 classes
    model=nn.Sequential(
        #layers
        nn.Conv2d(3,32,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64,128,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),# flatten layers
        nn.Linear(128 * 16 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(256, 4) # 4 classes
    ).to(device)
    
    # optimizer and loss
    opt= optim.AdamW(model.parameters(), 1e-4)
    loss_fn=nn.CrossEntropyLoss()
    
    # training: more training, more accuracy
    model.train()
    for epoch in range(25):
        running_loss=0
        for x, y in train_dl:
            opt.zero_grad()

            loss= loss_fn(model(x.to(device)),y.to(device))
            loss.backward()

            opt.step()
            running_loss += loss.item()

        print(f'Epoch {epoch+1}: loss was {running_loss}')
    

    # testing: go through test set, calculate average loss + accuracy
    model.eval()
    test_loss, correct=0.0, 0

    with  torch.no_grad():
        for x,y in test_dl:
            x,y=x.to(device), y.to(device)

            logits=model(x)
            test_loss+=loss_fn(logits, y).item() * y.size(0)

            preds=logits.argmax(dim=1)
            correct+=(preds==y).sum().item()

    test_loss/=len(test_dl.dataset)
    accuracy=100.0 * correct/ len(test_dl.dataset)
    print('test loss:',test_loss, 'Test accuracy',accuracy)


    # image: pick random test image, undo normalization, 
    # show image, predict and compare with ground truth
    model.eval()

    idx=random.randrange(len(test_dl.dataset))
    img, label=test_dl.dataset[idx]
    
    unnorm=img * 0.5 + 0.5
    plt.imshow(to_pil_image(unnorm))
    plt.axis('off')
    plt.title('sample from last set')
    plt.show()

    with torch.no_grad():
        logits=model(img.unsqueeze(0).to(device))
        pred=logits.argmax(1).item()
    class_names=test_dl.dataset.classes
    print(f"predicted class: {class_names[pred]}")
    print(f"ground truth: {class_names[label]}")

if __name__ == "__main__":
    main()