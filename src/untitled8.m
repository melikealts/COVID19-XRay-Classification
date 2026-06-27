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


load('covid_model_v2.mat', 'trainedNet');
disp('Model yüklendi!')

featureLayer    = 'new_conv';   % Son conv (özellik haritası)
reductionLayer  = 'pool10';     % Global avg pool → skaler çıkış üretir
inputSize       = [227 227];
classes         = categories(imdsTest.Labels);
numClasses      = numel(classes);


[YPred, ~] = classify(trainedNet, ...
    augmentedImageDatastore([227 227 3], imdsTest, 'ColorPreprocessing', 'gray2rgb'));


for i = 1:numClasses

    cls = classes{i};
    idx = find(imdsTest.Labels == cls, 1, 'first');

    % Görüntüyü oku ve hazırla
    imgPath    = imdsTest.Files{idx};
    imgOrig    = imread(imgPath);
    if size(imgOrig, 3) == 1
        imgOrig = repmat(imgOrig, [1 1 3]);
    end
    imgResized = imresize(imgOrig, inputSize);

    % Grad-CAM haritasını hesapla
    gcamMap = gradCAM(trainedNet, imgResized, cls, ...
                      'FeatureLayer',  featureLayer, ...
                      'ReductionLayer', reductionLayer);

    % Isı haritasını [0,1] aralığına normalize et
    gcamNorm = (gcamMap - min(gcamMap(:))) / (max(gcamMap(:)) - min(gcamMap(:)) + eps);

    % Jet colormap ile renkli harita oluştur (227x227x3 uint8)
    cmap       = colormap(jet(256));
    gcamIdx    = round(gcamNorm * 255) + 1;
    gcamColor  = reshape(cmap(gcamIdx(:), :), [inputSize(1) inputSize(2) 3]);
    gcamColor  = im2uint8(gcamColor);

    % Overlay: orijinal görüntü + ısı haritası (%50 saydamlık)
    imgFloat   = im2double(imgResized);
    heatFloat  = im2double(gcamColor);
    overlay    = imgFloat * 0.5 + heatFloat * 0.5;
    overlay    = im2uint8(overlay);

    % Tahmin etiketi
    predLabel  = char(YPred(idx));
    isCorrect  = strcmp(predLabel, cls);
    predColor  = 'green';
    if ~isCorrect
        predColor = 'red';
    end

    % Figure oluştur
    fig = figure('Name', sprintf('Grad-CAM: %s', cls), ...
                 'NumberTitle', 'off', ...
                 'Position', [100 100 900 340]);

    % --- Sol: Orijinal görüntü ---
    ax1 = subplot(1, 3, 1);
    imshow(imgResized, 'Parent', ax1);
    title(ax1, sprintf('Orijinal\nGerçek: %s', cls), ...
          'FontSize', 10, 'FontWeight', 'bold');

    % --- Orta: Saf ısı haritası ---
    ax2 = subplot(1, 3, 2);
    imagesc(ax2, gcamNorm);
    colormap(ax2, jet);
    cb = colorbar(ax2);
    cb.Label.String = 'Aktivasyon';
    axis(ax2, 'image');
    axis(ax2, 'off');
    title(ax2, 'Grad-CAM Isı Haritası', 'FontSize', 10, 'FontWeight', 'bold');

    % --- Sağ: Overlay ---
    ax3 = subplot(1, 3, 3);
    imshow(overlay, 'Parent', ax3);
    title(ax3, sprintf('Overlay\nTahmin: %s', predLabel), ...
          'FontSize', 10, 'FontWeight', 'bold', 'Color', predColor);

    sgtitle(sprintf('Grad-CAM Analizi — Sınıf: %s', cls), ...
            'FontSize', 13, 'FontWeight', 'bold');

    % Kaydet
    saveName = sprintf('gradcam_%s.png', strrep(cls, ' ', '_'));
    saveas(fig, saveName);
    fprintf('Kaydedildi: %s\n', saveName);
end

%% ---- Adım 5: Tüm sınıfları tek figure'da özet ----
figAll = figure('Name', 'Grad-CAM Özet', 'NumberTitle', 'off', ...
                'Position', [50 50 1400 700]);

for i = 1:numClasses
    cls = classes{i};
    idx = find(imdsTest.Labels == cls, 1, 'first');

    imgPath    = imdsTest.Files{idx};
    imgOrig    = imread(imgPath);
    if size(imgOrig, 3) == 1
        imgOrig = repmat(imgOrig, [1 1 3]);
    end
    imgResized = imresize(imgOrig, inputSize);

    gcamMap    = gradCAM(trainedNet, imgResized, cls, ...
                         'FeatureLayer',  featureLayer, ...
                         'ReductionLayer', reductionLayer);
    gcamNorm   = (gcamMap - min(gcamMap(:))) / (max(gcamMap(:)) - min(gcamMap(:)) + eps);

    cmap       = colormap(jet(256));
    gcamIdx    = round(gcamNorm * 255) + 1;
    gcamColor  = reshape(cmap(gcamIdx(:), :), [inputSize(1) inputSize(2) 3]);
    overlay    = im2uint8(im2double(imgResized) * 0.5 + im2double(im2uint8(gcamColor)) * 0.5);

    predLabel  = char(YPred(idx));
    isCorrect  = strcmp(predLabel, cls);
    predColor  = 'green';
    if ~isCorrect
        predColor = 'red';
    end

    % Üst satır: Orijinal
    ax = subplot(2, numClasses, i);
    imshow(imgResized, 'Parent', ax);
    title(ax, sprintf('%s\n(Gerçek)', cls), 'FontSize', 8, 'FontWeight', 'bold');

    % Alt satır: Overlay
    ax2 = subplot(2, numClasses, i + numClasses);
    imshow(overlay, 'Parent', ax2);
    title(ax2, sprintf('Tahmin: %s', predLabel), ...
          'FontSize', 8, 'FontWeight', 'bold', 'Color', predColor);
end

sgtitle('Grad-CAM Isı Haritaları — Tüm Sınıflar (Yeşil=Doğru, Kırmızı=Yanlış)', ...
        'FontSize', 13, 'FontWeight', 'bold');

saveas(figAll, 'gradcam_ozet_tum_siniflar.png');
disp('Özet Grad-CAM görseli kaydedildi: gradcam_ozet_tum_siniflar.png')
disp('Tüm Grad-CAM işlemleri tamamlandı!')
