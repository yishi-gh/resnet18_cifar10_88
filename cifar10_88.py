import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import os
from torch.optim.lr_scheduler import StepLR
from torchvision.transforms import RandomErasing
from torch.optim.lr_scheduler import CosineAnnealingLR


if __name__ == '__main__':
    # 定义用于训练集的数据转换，运用数据增强
    transform_train = transforms.Compose([
        # 将图像从 32x32 放大到 128x128 
        # transforms.Resize(128),
        transforms.RandomCrop(32, padding=4), # 随机裁剪 32x32，添加4的边缘
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20), # 随机旋转20度
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2), # 随机改变颜色
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)) # 随机擦除
    ])

    # 定义用于测试集的数据转换
    # 必须和训练集保持一致的最终尺寸
    transform_test = transforms.Compose([
        # transforms.CenterCrop(32), # 中心裁剪 32x32
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    # 加载训练集和测试集
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    # 定义 CIFAR-10 的 10 个类别名称
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # 创建训练集加载器
    # 注意：在Windows上，num_workers通常需要设置为0来避免多进程错误
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)

    # 创建测试集加载器
    testloader = torch.utils.data.DataLoader(testset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    
    # 定义 ResNet-18 模型
    net = models.resnet18(weights=None)
    nclass = 10 

    # 修改ResNet18网络结构以适应32x32的图像
    net.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1, bias=False)
    # 移除原版ResNet中conv1层后的最大池化层
    net.maxpool = nn.Identity()

    # 将最后的全连接层改掉
    num_ftrs = net.fc.in_features
    net.fc = nn.Sequential(
        nn.Dropout(0.5), # 在全连接层前增加 Dropout
        nn.Linear(num_ftrs, nclass)
    )
    
    # 训练的周期数
    num_epochs = 100
    
    # 检查是否有可用的 GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    net.to(device)

    # 使用交叉熵损失函数
    criterion = nn.CrossEntropyLoss()

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    # 使用余弦退火，让学习率在全部epoch内平滑下降
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # 从这里开始添加加载代码以实现断点续训
    checkpoint_path = './cifar10_checkpoint_4.pth' 
    start_epoch = 0

    if os.path.exists(checkpoint_path):
        print(f"检测到保存点：{checkpoint_path}，正在加载...")
        checkpoint = torch.load(checkpoint_path)
        net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        loss = checkpoint['loss']
        print(f"成功加载！将从第 {start_epoch} 个周期继续训练，上次损失为 {loss:.3f}")
    else:
        print("未找到保存点，从头开始训练...")

    print(f"开始训练，总计 {num_epochs} 个周期...")

    for epoch in range(start_epoch, num_epochs):
        # 确保模型处于训练模式
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 100 == 99:
                print(f"[周期 {epoch + 1}, 批次 {i + 1}] 平均损失: {running_loss / 100:.3f}")
                running_loss = 0.0
        
        # 将模型设置为评估模式
        # 每2个周期或在第一个周期结束时进行一次准确度测试
        if (epoch + 1) % 2 == 0 or epoch == 0:
            net.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data in testloader:
                    images, labels = data[0].to(device), data[1].to(device)
                    outputs = net(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            accuracy = 100 * correct / total
            print('在 10000 张测试图片上的准确率: %d %%' % accuracy)
            
            # 保存模型进度
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
            }
            
            torch.save(checkpoint, checkpoint_path)
            print(f"模型在周期 {epoch + 1} 成功保存到文件。")
            
        

    print('训练完成!')