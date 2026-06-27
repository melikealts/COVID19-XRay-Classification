clc; clear; close all;


root = 'C:\Users\altas\OneDrive\Desktop\COVID-19_Radiography_Dataset';

covidFiles  = dir(fullfile(root, 'COVID',           'images', '*.png'));
normalFiles = dir(fullfile(root, 'Normal',          'images', '*.png'));
lungFiles   = dir(fullfile(root, 'Lung_Opacity',    'images', '*.png'));
viralFiles  = dir(fullfile(root, 'Viral Pneumonia', 'images', '*.png'));

covidPaths  = fullfile({covidFiles.folder},  {covidFiles.name});
normalPaths = fullfile({normalFiles.folder}, {normalFiles.name});
lungPaths   = fullfile({lungFiles.folder},   {lungFiles.name});
viralPaths  = fullfile({viralFiles.folder},  {viralFiles.name});

allFiles  = [covidPaths, normalPaths, lungPaths, viralPaths];
covidLabels  = repmat(categorical({'COVID'}),           1, numel(covidPaths));
normalLabels = repmat(categorical({'Normal'}),          1, numel(normalPaths));
lungLabels   = repmat(categorical({'Lung_Opacity'}),    1, numel(lungPaths));
viralLabels  = repmat(categorical({'Viral_Pneumonia'}), 1, numel(viralPaths));

allLabels   = [covidLabels, normalLabels, lungLabels, viralLabels];
imds        = imageDatastore(allFiles);
imds.Labels = allLabels';

rng(42);
[~, imdsTemp] = splitEachLabel(imds, 0.70, 'randomized');
[~, imdsTest] = splitEachLabel(imdsTemp, 0.50, 'randomized');

inputSize = [227 227 3];
augTest = augmentedImageDatastore(inputSize, imdsTest, ...
    'ColorPreprocessing', 'gray2rgb');


load('covid_model_v2.mat', 'trainedNet');
disp('Model yüklendi!')


disp('Skorlar hesaplanıyor...')
[YPred, scores] = classify(trainedNet, augTest);
YTest = imdsTest.Labels;

classes = categories(YTest);
numClasses = numel(classes);


figure('Name','ROC Eğrileri','NumberTitle','off','Position',[100 100 700 600]);
colors = lines(numClasses);
hold on;

aucValues = zeros(1, numClasses);
for i = 1:numClasses
    binaryTrue  = (YTest == classes{i});
    classScores = scores(:, i);
    [X, Y, ~, AUC] = perfcurve(binaryTrue, classScores, true);
    aucValues(i) = AUC;
    plot(X, Y, 'Color', colors(i,:), 'LineWidth', 2, ...
        'DisplayName', sprintf('%s (AUC = %.4f)', classes{i}, AUC));
end

plot([0 1],[0 1],'k--','DisplayName','Rastgele Sınıflandırıcı');
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title('ROC Eğrileri – COVID-19 Sınıflandırma (One-vs-Rest)');
legend('Location','southeast');
grid on;
hold off;
saveas(gcf, 'roc_curves.png');
fprintf('\nAUC Değerleri:\n');
for i = 1:numClasses
    fprintf('  %-20s: %.4f\n', classes{i}, aucValues(i));
end
fprintf('  Ortalama AUC   : %.4f\n', mean(aucValues));


featureLayer   = 'new_conv';
reductionLayer = 'pool10';


figure('Name','Grad-CAM Isı Haritaları','NumberTitle','off', ...
       'Position',[100 100 1100 900]);

sampleIdx = zeros(1, numClasses);
for i = 1:numClasses
    idx = find(YTest == classes{i}, 1, 'first');
    sampleIdx(i) = idx;
end

for i = 1:numClasses
    idx = sampleIdx(i);

    % Görüntüyü oku ve yeniden boyutlandır
    imgPath = imdsTest.Files{idx};
    img     = imread(imgPath);
    if size(img,3) == 1
        img = repmat(img, [1 1 3]);
    end
    imgResized = imresize(img, inputSize(1:2));

    % Grad-CAM hesapla
    gcamMap = gradCAM(trainedNet, imgResized, classes{i}, ...
                      'FeatureLayer', 'new_conv', ...
                      'ReductionLayer', 'pool10');

    % Görselleştir
    subplot(2, numClasses, i);
    imshow(imgResized);
    title(sprintf('Gerçek: %s', classes{i}), 'FontSize', 9);

    subplot(2, numClasses, i + numClasses);
    imshow(imgResized);
    hold on;
    imagesc(gcamMap, 'AlphaData', 0.5);
    colormap('jet');
    colorbar;
    hold off;
    predLabel = char(YPred(idx));
    title(sprintf('Tahmin: %s', predLabel), 'FontSize', 9, ...
          'Color', strcmp(predLabel, char(classes{i})) * [0 0.6 0] + ...
                   ~strcmp(predLabel, char(classes{i})) * [0.8 0 0]);
end

sgtitle('Grad-CAM Isı Haritaları – Her Sınıftan Bir Örnek', 'FontSize', 13);
saveas(gcf, 'gradcam_heatmaps.png');

disp('ROC ve Grad-CAM grafikleri kaydedildi!')
fprintf('Dosyalar: roc_curves.png | gradcam_heatmaps.png\n')