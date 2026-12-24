'use client';

import { useEffect, useState, use, useMemo, useCallback, useRef } from 'react';
import { LuImageOff, LuLoader, LuBan } from 'react-icons/lu';
import { FaChevronLeft } from 'react-icons/fa';
import { VirtuosoGrid } from 'react-virtuoso';
import DatasetImageCard from '@/components/DatasetImageCard';
import DatasetImageViewer from '@/components/DatasetImageViewer';
import { Button } from '@headlessui/react';
import AddImagesModal, { openImagesModal, useOpenImagesModalOnDrag } from '@/components/AddImagesModal';
import { TopBar, MainContent } from '@/components/layout';
import { apiClient } from '@/utils/api';
import useSettings from '@/hooks/useSettings';
import { pathJoin } from '@/utils/basic';
import AutoCaptionButton from '@/components/AutoCaptionButton';
import { openCaptionDatasetModal } from '@/components/CaptionDatasetModal';
import DatasetActionBar from '@/components/DatasetActionBar';
import CaptionMonitor from '@/components/CaptionMonitor';
import CaptionExtSelect from '@/components/CaptionExtSelect';

export default function DatasetPage({ params }: { params: Promise<{ datasetName: string }> }) {
  const [imgList, setImgList] = useState<{ img_path: string }[]>([]);
  const [isAutoCaptioning, setIsAutoCaptioning] = useState(false);
  const usableParams = use(params);
  const datasetName = usableParams.datasetName;
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const { settings, isSettingsLoaded } = useSettings();
  const [selectedImgPath, setSelectedImgPath] = useState<string | null>(null);
  const [captionExt, setCaptionExt] = useState<string>('txt');
  const [captionRefreshKeys, setCaptionRefreshKeys] = useState<Record<string, number>>({});
  const [scrollParent, setScrollParent] = useState<HTMLDivElement | null>(null);
  const [captionBarHeight, setCaptionBarHeight] = useState(0);
  const scrollParentCallback = useCallback((el: HTMLDivElement | null) => setScrollParent(el), []);
  const isRefreshingRef = useRef(false);
  // Bumped to rescan the dataset for caption variants (img.txt, img.h3.txt, ...).
  const [captionExtScanKey, setCaptionExtScanKey] = useState(0);

  // Remember the chosen caption variant per dataset (per-browser convenience only).
  const captionExtStorageKey = `aitk.captionExt.${datasetName}`;
  useEffect(() => {
    try {
      const saved = localStorage.getItem(captionExtStorageKey);
      if (saved) setCaptionExt(saved);
    } catch {}
  }, [captionExtStorageKey]);
  const setCaptionExtPersisted = (value: string) => {
    setCaptionExt(value);
    try {
      if (value) localStorage.setItem(captionExtStorageKey, value);
    } catch {}
  };

  // Rescan when an auto-caption job finishes so new variants show up.
  const wasAutoCaptioning = useRef(false);
  useEffect(() => {
    if (wasAutoCaptioning.current && !isAutoCaptioning) setCaptionExtScanKey(k => k + 1);
    wasAutoCaptioning.current = isAutoCaptioning;
  }, [isAutoCaptioning]);

  // The files with no caption (no caption file, or an empty one) for the chosen variant.
  // A snapshot: a file captioned while the filter is on stays in view until the next scan.
  const [uncaptioned, setUncaptioned] = useState<Set<string>>(new Set());
  const [showUncaptioned, setShowUncaptioned] = useState(false);
  const uncaptionedReqId = useRef(0);
  const scanUncaptioned = useCallback(() => {
    const id = ++uncaptionedReqId.current;
    return apiClient
      .post('/api/datasets/uncaptioned', { datasetName, ext: captionExt })
      .then((res: any) => {
        if (id !== uncaptionedReqId.current) return;
        const { root, images } = res.data;
        setUncaptioned(new Set<string>(images.map((subPath: string) => root + subPath)));
        if (images.length === 0) setShowUncaptioned(false);
      })
      .catch(error => {
        if (id !== uncaptionedReqId.current) return;
        console.error('Error finding files without a caption:', error);
        setUncaptioned(new Set());
        setShowUncaptioned(false);
      });
  }, [datasetName, captionExt]);
  useEffect(() => {
    scanUncaptioned();
  }, [scanUncaptioned, captionExtScanKey]);
  const toggleUncaptioned = () => {
    setShowUncaptioned(on => !on);
    scanUncaptioned(); // captions may have been edited since the last scan
  };

  // rescanCaptions is false on first load: CaptionExtSelect already scans on mount
  const refreshImageList = (dbName: string, rescanCaptions = true) => {
    if (rescanCaptions) setCaptionExtScanKey(k => k + 1);
    // Only allow one listImages request in flight at a time.
    if (isRefreshingRef.current) return;
    isRefreshingRef.current = true;
    setStatus('loading');
    apiClient
      .post('/api/datasets/listImages', { datasetName: dbName })
      .then((res: any) => {
        const data = res.data;
        // Server sends a shared root (with trailing OS separator) + each file's sub-path to
        // keep the payload small. Plain concat rebuilds the native absolute path on any OS.
        // Server already sorts; avoid a client-side sort on large lists.
        const root = data.root;
        setImgList(data.images.map((subPath: string) => ({ img_path: root + subPath })));
        setStatus('success');
      })
      .catch(error => {
        console.error('Error fetching images:', error);
        setStatus('error');
      })
      .finally(() => {
        isRefreshingRef.current = false;
      });
  };
  useOpenImagesModalOnDrag(datasetName, () => refreshImageList(datasetName));

  const shownList = useMemo(
    () => (showUncaptioned ? imgList.filter(img => uncaptioned.has(img.img_path)) : imgList),
    [imgList, showUncaptioned, uncaptioned],
  );
  const imgPaths = useMemo(() => shownList.map(img => img.img_path), [shownList]);

  useEffect(() => {
    if (datasetName) {
      refreshImageList(datasetName, false);
    }
  }, [datasetName]);

  const PageInfoContent = useMemo(() => {
    let icon = null;
    let text = '';
    let subtitle = '';
    let showIt = false;
    let bgColor = '';
    let textColor = '';
    let iconColor = '';

    if (status == 'loading') {
      icon = <LuLoader className="animate-spin w-8 h-8" />;
      text = 'Loading Images';
      subtitle = 'Please wait while we fetch your dataset images...';
      showIt = true;
      bgColor = 'bg-gray-800/50';
      textColor = 'text-gray-100';
      iconColor = 'text-gray-400';
    }
    if (status == 'error') {
      icon = <LuBan className="w-8 h-8" />;
      text = 'Error Loading Images';
      subtitle = 'There was a problem fetching the images. Please try refreshing the page.';
      showIt = true;
      bgColor = 'bg-red-600/20';
      textColor = 'text-red-100';
      iconColor = 'text-red-400';
    }
    if (status == 'success' && imgList.length === 0) {
      icon = <LuImageOff className="w-8 h-8" />;
      text = 'No Images Found';
      subtitle = 'This dataset is empty. Click "Add Images" to get started.';
      showIt = true;
      bgColor = 'bg-gray-800/50';
      textColor = 'text-gray-100';
      iconColor = 'text-gray-400';
    }

    if (!showIt) return null;

    return (
      <div
        className={`mt-10 flex flex-col items-center justify-center py-16 px-8 rounded-xl border-2 border-gray-700 border-dashed ${bgColor} ${textColor} mx-auto max-w-md text-center`}
      >
        <div className={`${iconColor} mb-4`}>{icon}</div>
        <h3 className="text-lg font-semibold mb-2">{text}</h3>
        <p className="text-sm opacity-75 leading-relaxed">{subtitle}</p>
      </div>
    );
  }, [status, imgList.length]);

  return (
    <>
      {/* Fixed top bar */}
      <TopBar>
        <div className="flex-shrink-0">
          <Button className="text-gray-500 dark:text-gray-300 px-2 sm:px-3 mt-1" onClick={() => history.back()}>
            <FaChevronLeft />
          </Button>
        </div>
        <div className="min-w-0 flex-shrink flex items-center gap-2">
          <h1 className="text-base sm:text-lg truncate">
            <span className="hidden sm:inline">Dataset: </span>
            {datasetName}
          </h1>
          {/* Item counter: every media file in the dataset (images, videos, audio).
              Hidden until the first successful load so it never flashes a false 0;
              keeps the previous count during refreshes. */}
          {(status === 'success' || imgList.length > 0) && (
            <span
              className="flex-shrink-0 inline-flex items-center rounded-full bg-slate-700 px-2.5 py-0.5 text-xs sm:text-sm font-medium text-gray-200"
              title="Total media items in this dataset (images, videos, and audio)"
            >
              {imgList.length.toLocaleString()} {imgList.length === 1 ? 'item' : 'items'}
            </span>
          )}
        </div>
        <div className="flex-1"></div>
        <div className="flex-shrink-0 flex items-center gap-1 sm:gap-2">
          <div className="flex items-center gap-1">
            <label
              className="text-xs text-gray-400 hidden sm:inline whitespace-nowrap"
              title="Which caption variant to show and edit, e.g. txt = img.txt, h3.txt = img.h3.txt"
            >
              Captions
            </label>
            <CaptionExtSelect
              className="w-56"
              datasetName={datasetName}
              value={captionExt}
              onChange={setCaptionExtPersisted}
              refreshToken={captionExtScanKey}
            />
          </div>
          <AutoCaptionButton
            datasetPath={`${pathJoin(settings.DATASETS_FOLDER, datasetName)}`}
            setIsAutoCaptioning={setIsAutoCaptioning}
            captionExt={captionExt}
          />
          <Button
            className="text-white bg-slate-600 px-2 sm:px-3 py-1 rounded-md text-sm sm:text-base whitespace-nowrap"
            onClick={() => openImagesModal(datasetName, () => refreshImageList(datasetName))}
          >
            <span className="sm:hidden">+ Add</span>
            <span className="hidden sm:inline">Add Images</span>
          </Button>
          <DatasetActionBar datasetName={datasetName} />
        </div>
      </TopBar>
      <MainContent
        ref={scrollParentCallback}
        belowTopBar
        className="transition-[bottom] duration-300"
        style={{ bottom: `${captionBarHeight}px` }}
      >
        {PageInfoContent}
        {status === 'success' && imgList.length > 0 && (uncaptioned.size > 0 || showUncaptioned) && (
          <button
            type="button"
            aria-pressed={showUncaptioned}
            onClick={toggleUncaptioned}
            className={`mb-3 inline-flex items-center rounded-full px-3 py-1 text-sm font-medium whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-400 ${
              showUncaptioned ? 'bg-blue-600 text-white' : 'bg-slate-700 text-gray-200 hover:bg-slate-600'
            }`}
            title={
              showUncaptioned
                ? 'Show every file again'
                : `Show only the files that still need a .${captionExt} caption: no caption file, or an empty one`
            }
          >
            {uncaptioned.size.toLocaleString()} without a caption
          </button>
        )}
        {status === 'success' && imgList.length > 0 && scrollParent && (
          <VirtuosoGrid
            totalCount={shownList.length}
            customScrollParent={scrollParent}
            overscan={400}
            listClassName="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4"
            itemContent={index => {
              const img = shownList[index];
              if (!img) return null;
              return (
                <DatasetImageCard
                  alt="image"
                  isAutoCaptioning={isAutoCaptioning}
                  imageUrl={img.img_path}
                  onDelete={() => refreshImageList(datasetName)}
                  onImageClick={() => setSelectedImgPath(img.img_path)}
                  onRecaption={() =>
                    openCaptionDatasetModal(`${pathJoin(settings.DATASETS_FOLDER, datasetName)}`, undefined, {
                      defaultCaptionExt: captionExt,
                      onlyFiles: [img.img_path],
                    })
                  }
                  captionRefreshKey={captionRefreshKeys[img.img_path] || 0}
                  observerRoot={scrollParent}
                  captionExt={captionExt}
                />
              );
            }}
            computeItemKey={index => shownList[index]?.img_path ?? index}
          />
        )}
        {/* Baseline gap below the last row of cards. The caption bar itself is handled by
            shrinking MainContent's bottom to the bar height, so no dynamic spacer is needed. */}
        <div className="h-6" />
      </MainContent>
      <AddImagesModal />
      {isSettingsLoaded && (
        <CaptionMonitor
          datasetPath={`${pathJoin(settings.DATASETS_FOLDER, datasetName)}`}
          onHeightChange={setCaptionBarHeight}
        />
      )}
      <DatasetImageViewer
        imgPath={selectedImgPath}
        imageList={imgPaths}
        onChange={setSelectedImgPath}
        refreshImages={() => refreshImageList(datasetName)}
        onCaptionSaved={path => setCaptionRefreshKeys(prev => ({ ...prev, [path]: (prev[path] || 0) + 1 }))}
        captionExt={captionExt}
      />
    </>
  );
}
