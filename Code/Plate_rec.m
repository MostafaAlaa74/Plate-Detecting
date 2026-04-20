function [bestBbox, croppedPlate, scoreLog] = plate_rec_v2(inputPath)
% =========================================================================
% ECE 228 - ALPR | Stage 1: v2 Logic with Custom Visualization UI
% =========================================================================

    % --- 1. LOAD & VALIDATE INPUT ---
    if ischar(inputPath) || isstring(inputPath)
        imgRGB = imread(char(inputPath));
    elseif isnumeric(inputPath) && ndims(inputPath) >= 2
        imgRGB = inputPath;
    else
        error('Invalid input');
    end
    
    if ~isa(imgRGB, 'uint8')
        imgRGB = im2uint8(imgRGB);
    end
    if size(imgRGB, 3) == 1
        imgRGB = cat(3, imgRGB, imgRGB, imgRGB);
    end

    imgH = size(imgRGB, 1);
    imgW = size(imgRGB, 2);
    imgCenterX = imgW / 2.0;

    bestBbox = [];
    croppedPlate = [];
    scoreLog = table();

    % --- 2. PRE-PROCESSING ---
    grayImg = rgb2gray(imgRGB);
    claheImg = adapthisteq(grayImg, 'ClipLimit', 0.02, 'NumTiles', [8, 8]);
    gaussKernel = fspecial('gaussian', [5, 5], 1.2);
    smoothImg = imfilter(claheImg, gaussKernel, 'replicate');

    % --- 3. EDGE DETECTION ---
    [~, autoThresh] = edge(smoothImg, 'sobel');
    edgeImgFull = edge(smoothImg, 'sobel', autoThresh * 0.65);
    edgeImgVert = edge(smoothImg, 'sobel', autoThresh * 0.65, 'vertical');
    edgeImgHorz = edge(smoothImg, 'sobel', autoThresh * 0.65, 'horizontal');

    % --- 4. MORPHOLOGY ---
    seClose = strel('rectangle', [4, 60]);
    morphImg = imclose(edgeImgVert, seClose);
    morphImg = imopen(morphImg, strel('rectangle', [2, 2]));
    morphImg = imfill(morphImg, 'holes');
    morphImg = bwareaopen(morphImg, 70);

    % --- 5. REGION EXTRACTION & HARD FILTERS ---
    stats = regionprops(morphImg, 'BoundingBox', 'Area', 'Extent');

    minWidth = 0.05 * imgW;
    maxWidth = 0.60 * imgW;
    safeYTop = 0.45 * imgH;
    safeYBot = 0.95 * imgH;
    safeXLeft = 0.10 * imgW;
    safeXRight = 0.90 * imgW;

    logRows = {};

    for k = 1:length(stats)
        bb = stats(k).BoundingBox;
        x = bb(1); y = bb(2); w = bb(3); h = bb(4);
        A = stats(k).Area;
        E = stats(k).Extent;

        ar = w / max(h, 1);

        if ar < 2.0 || ar > 5.5, continue; end
        if E <= 0.25, continue; end
        if A < 70, continue; end
        if w < minWidth || w > maxWidth, continue; end
        if y < safeYTop || (y + h) > safeYBot, continue; end
        if x < safeXLeft || (x + w) > safeXRight, continue; end

        % --- 6. HEURISTIC SCORING ---
        r1 = max(1, round(y)); r2 = min(imgH, round(y + h - 1));
        c1 = max(1, round(x)); c2 = min(imgW, round(x + w - 1));
        boxPixels = (r2 - r1 + 1) * (c2 - c1 + 1);

        % Feature 1: Edge Density
        roiFull = edgeImgFull(r1:r2, c1:c2);
        edgeDensity = sum(roiFull(:)) / boxPixels;

        % Feature 2: Illumination-Normalised Contrast (CV)
        roiClahe = double(claheImg(r1:r2, c1:c2));
        roiMean = mean(roiClahe(:));
        roiStd = std(roiClahe(:));
        if roiMean < 1.0
            contrastCV = 0;
        else
            contrastCV = roiStd / roiMean;
        end
        contrastCV = min(contrastCV / 0.6, 1.0);

        % Feature 3: H/V Edge Balance Ratio
        roiVert = edgeImgVert(r1:r2, c1:c2);
        roiHorz = edgeImgHorz(r1:r2, c1:c2);
        nVert = sum(roiVert(:));
        nHorz = sum(roiHorz(:));
        edgeSum = nVert + nHorz;
        if edgeSum < 1
            hvRatio = 0;
        else
            hvRatio = min(nVert, nHorz) / max(nVert, nHorz + eps);
        end

        % Feature 4: Mean Brightness
        meanBrightness = roiMean / 255.0;

        % Feature 5: Centre Multiplier
        boxCentreX = x + w / 2.0;
        centerMultiplier = 1.0 - (abs(boxCentreX - imgCenterX) / imgCenterX);

        % Feature 6: Cross-Axis Bonus
        tolerance = 0.08 * imgW;
        if (x - tolerance < imgCenterX) && (x + w + tolerance > imgCenterX)
            crossBonus = 3.0;
        else
            crossBonus = 1.0;
        end

        % Feature 7: Bottom Bonus (Windowed gate)
        bottomEdgeFrac = (y + h) / imgH;
        if bottomEdgeFrac >= 0.55 && bottomEdgeFrac <= 0.95
            bottomBonus = bottomEdgeFrac;
        else
            bottomBonus = 0.0;
        end

        % Final Score
        finalScore = edgeDensity * contrastCV * hvRatio * meanBrightness * ...
                     centerMultiplier * crossBonus * bottomBonus * sqrt(A);

        logRows{end+1} = {x, y, w, h, A, edgeDensity, contrastCV, hvRatio, ...
                          meanBrightness, bottomBonus, finalScore}; %#ok<AGROW>
    end

    % --- 7. SELECTION & DYNAMIC CROPPING ---
    if isempty(logRows)
        % No candidate found, but still show UI
        visualize_pipeline(imgRGB, claheImg, edgeImgFull, morphImg, scoreLog, bestBbox, safeXLeft, safeYTop, safeXRight-safeXLeft, safeYBot-safeYTop);
        return;
    end

    scoreLog = cell2table(vertcat(logRows{:}), ...
        'VariableNames', {'X', 'Y', 'W', 'H', 'Area', 'EdgeDensity', ...
                          'ContrastCV', 'HVRatio', 'MeanBrightness', 'BottomBonus', 'FinalScore'});

    for col = 1:width(scoreLog)
        if iscell(scoreLog{:, col})
            scoreLog.(scoreLog.Properties.VariableNames{col}) = cell2mat(scoreLog{:, col});
        end
    end

    scoreLog = sortrows(scoreLog, 'FinalScore', 'descend');

    bestBbox = [scoreLog.X(1), scoreLog.Y(1), scoreLog.W(1), scoreLog.H(1)];

    padX = max(15, floor(bestBbox(3) * 0.10));
    padY = max(5, floor(bestBbox(4) * 0.15));

    xCrop = max(1, round(bestBbox(1)) - padX);
    yCrop = max(1, round(bestBbox(2)) - padY);
    xEnd = min(imgW, round(bestBbox(1) + bestBbox(3) - 1) + padX);
    yEnd = min(imgH, round(bestBbox(2) + bestBbox(4) - 1) + padY);

    croppedPlate = imgRGB(yCrop:yEnd, xCrop:xEnd, :);

    % --- 8. VISUALIZATION ---
    visualize_pipeline(imgRGB, claheImg, edgeImgFull, morphImg, scoreLog, bestBbox, safeXLeft, safeYTop, safeXRight-safeXLeft, safeYBot-safeYTop);
end

% =========================================================================
% CUSTOM VISUALIZATION HELPER
% =========================================================================
function visualize_pipeline(imgRGB, claheImg, edgeImgFull, morphImg, scoreLog, bestBbox, roiX, roiY, roiW, roiH)
    hFig = figure('Name', 'ALPR v2 - Custom UI', 'NumberTitle', 'off', 'Color', [0.12 0.12 0.12], 'Position', [40, 40, 1200, 680]);

    % 1. Original + ROI
    subplot(2, 3, 1); imshow(imgRGB); hold on;
    rectangle('Position', [roiX, roiY, roiW, roiH], 'EdgeColor', 'y', 'LineWidth', 2, 'LineStyle', '--');
    title('1. Original + ROI Search Zone', 'Color', 'w', 'FontSize', 10);

    % 2. CLAHE
    subplot(2, 3, 2); imshow(claheImg);
    title('2. Brightness Map (CLAHE)', 'Color', 'w', 'FontSize', 10);

    % 3. Edges
    subplot(2, 3, 3); imshow(edgeImgFull);
    title('3. Texture (Full Edges)', 'Color', 'w', 'FontSize', 10);

    % 4. Morph Blocks
    subplot(2, 3, 4); imshow(morphImg);
    title('4. Morphological Blocks', 'Color', 'w', 'FontSize', 10);

    % 5. Detection Overlay
    subplot(2, 3, 5); imshow(imgRGB); hold on;
    rectangle('Position', [roiX, roiY, roiW, roiH], 'EdgeColor', 'y', 'LineWidth', 1.5, 'LineStyle', '--');

    if ~isempty(scoreLog) && height(scoreLog) > 0
        for k = 1:height(scoreLog)
            gb = [scoreLog.X(k), scoreLog.Y(k), scoreLog.W(k), scoreLog.H(k)];
            rectangle('Position', gb, 'EdgeColor', [0.2, 0.5, 1.0], 'LineWidth', 1.0);
        end
    end
    if ~isempty(bestBbox)
        rectangle('Position', bestBbox, 'EdgeColor', [0.1, 0.9, 0.1], 'LineWidth', 3.0);
    end
    hold off;
    title('5. Logic Evaluation (v2 Scoring)', 'Color', 'w', 'FontSize', 10);

    % 6. Cropped Plate
    subplot(2, 3, 6);
    if ~isempty(bestBbox)
        padX = max(15, floor(bestBbox(3) * 0.10));
        padY = max(5, floor(bestBbox(4) * 0.15));
        xCrop = max(1, round(bestBbox(1)) - padX);
        yCrop = max(1, round(bestBbox(2)) - padY);
        xEnd = min(size(imgRGB,2), round(bestBbox(1) + bestBbox(3) - 1) + padX);
        yEnd = min(size(imgRGB,1), round(bestBbox(2) + bestBbox(4) - 1) + padY);

        imshow(imgRGB(yCrop:yEnd, xCrop:xEnd, :));
        title('6. Cropped Plate (Dynamic Padding)', 'Color', [0.1 0.9 0.1], 'FontSize', 11, 'FontWeight', 'bold');
    else
        imshow(zeros(60, 200, 3, 'uint8'));
        text(100, 30, 'NO PLATE DETECTED', 'Color', 'red', 'FontSize', 12, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
        title('6. Cropped Plate', 'Color', 'w', 'FontSize', 10);
    end

    axList = findall(hFig, 'Type', 'axes');
    for ax = axList(:)'
        set(ax, 'Color', [0.08 0.08 0.08]);
        ax.XColor = [0.6 0.6 0.6]; ax.YColor = [0.6 0.6 0.6];
    end
    sgtitle('ALPR Stage 1: v2 Logic with Custom Interface', 'Color', 'w', 'FontSize', 14, 'FontWeight', 'bold');
end