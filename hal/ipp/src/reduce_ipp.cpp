// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "ipp_hal_core.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <type_traits>

#if IPP_VERSION_X100 >= 700

#ifdef IPP_CALLS_ENFORCED
static constexpr bool enforceIPP = true;
#else
static constexpr bool enforceIPP = false;
#endif

using ReduceRowFunc = IppStatus (*)(const void* src, int width, void* dst);

template<typename T, int cn, auto fn>
static IppStatus sumRow(const void* src, int width, void* dst)
{
    const IppiSize roi = { width, 1 };
    const int step = width * cn * (int)sizeof(T);
    if constexpr (std::is_same_v<T, Ipp32f>)
        return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, step, roi, (Ipp64f*)dst, ippAlgHintAccurate);
    else
        return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, step, roi, (Ipp64f*)dst);
}

template<int cn, auto fn>
static IppStatus sumRow16s(const void* src, int width, void* dst)
{
    // Sum long rows in blocks and combine the partial sums in double.
    const int blockWidth = 1 << 16;
    int count = std::min(width, blockWidth);
    IppStatus status = sumRow<Ipp16s, cn, fn>(src, count, dst);
    for (int x = count; status >= 0 && x < width; x += count)
    {
        count = std::min(width - x, blockWidth);
        Ipp64f partial[cn];
        status = sumRow<Ipp16s, cn, fn>((const Ipp16s*)src + (size_t)x * cn, count, partial);
        if (status < 0)
            return status;
        for (int c = 0; c < cn; ++c)
            ((Ipp64f*)dst)[c] += partial[c];
    }
    return status;
}

template<typename T, int cn, auto fn>
static IppStatus sumSqrRow(const void* src, int width, void* dst)
{
    const T* row = (const T*)src;
    const IppiSize roi = { width, 1 };
    const int step = width * cn * (int)sizeof(T);
    if constexpr (std::is_same_v<T, Ipp32f>)
        return CV_INSTRUMENT_FUN_IPP(fn, row, step, row, step, roi, (Ipp64f*)dst, ippAlgHintAccurate);
    else
        return CV_INSTRUMENT_FUN_IPP(fn, row, step, row, step, roi, (Ipp64f*)dst);
}

static IppStatus sumSqrRow16s(const void* src, int width, void* dst)
{
    const Ipp16s* row = (const Ipp16s*)src;
    const IppiSize roi = { width, 1 };
    Ipp16s minVal = 0;
    IppStatus status = CV_INSTRUMENT_FUN_IPP(ippiMin_16s_C1R, row, width * (int)sizeof(Ipp16s), roi, &minVal);
    if (status < 0)
        return status;
    if (minVal != SHRT_MIN)
        return sumSqrRow<Ipp16s, 1, ippiDotProd_16s64f_C1R>(src, width, dst);

    // Rows with the minimum 16S value are summed here in 64-bit integers.
    int64 sum = 0;
    for (int x = 0; x < width; ++x)
        sum += (int)row[x] * row[x];
    *(Ipp64f*)dst = (Ipp64f)sum;
    return ippStsNoErr;
}

static IppStatus sumSqrRow64f(const void* src, int width, void* dst)
{
    return CV_INSTRUMENT_FUN_IPP(ippsDotProd_64f, (const Ipp64f*)src, (const Ipp64f*)src, width, (Ipp64f*)dst);
}

template<typename T, auto fn>
static IppStatus ippsReduceRow(const void* src, int width, void* dst)
{
    return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, width, (T*)dst);
}

template<typename T, int cn, auto fn>
static IppStatus minMaxRow(const void* src, int width, void* dst)
{
    const IppiSize roi = { width, 1 };
    return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, width * cn * (int)sizeof(T), roi, (T*)dst);
}

template<typename T, int cn, auto minFn, auto maxFn>
static ReduceRowFunc getMinMaxRow(int op)
{
    return op == cv::REDUCE_MIN ? minMaxRow<T, cn, minFn> : minMaxRow<T, cn, maxFn>;
}

static ReduceRowFunc getReduceRowFunc(int op, int src_type, int ddepth, int width)
{
    const int depth = CV_MAT_DEPTH(src_type);
    const int cn = CV_MAT_CN(src_type);
    const int len = width * cn;
    if (!enforceIPP && (len < 16 || width <= 4)) // Short rows do not pay for one IPP call per row.
        return nullptr;

    if (op == cv::REDUCE_MIN || op == cv::REDUCE_MAX)
    {
        if (ddepth != depth)
            return nullptr;
        switch (src_type)
        {
        case CV_8UC1:  return getMinMaxRow<Ipp8u,  1, ippiMin_8u_C1R,  ippiMax_8u_C1R>(op);
        case CV_8UC3:  return getMinMaxRow<Ipp8u,  3, ippiMin_8u_C3R,  ippiMax_8u_C3R>(op);
        case CV_8UC4:  return getMinMaxRow<Ipp8u,  4, ippiMin_8u_C4R,  ippiMax_8u_C4R>(op);
        case CV_16UC1: return getMinMaxRow<Ipp16u, 1, ippiMin_16u_C1R, ippiMax_16u_C1R>(op);
        case CV_16UC3: return getMinMaxRow<Ipp16u, 3, ippiMin_16u_C3R, ippiMax_16u_C3R>(op);
        case CV_16UC4: return getMinMaxRow<Ipp16u, 4, ippiMin_16u_C4R, ippiMax_16u_C4R>(op);
        case CV_16SC1: return getMinMaxRow<Ipp16s, 1, ippiMin_16s_C1R, ippiMax_16s_C1R>(op);
        case CV_16SC3: return getMinMaxRow<Ipp16s, 3, ippiMin_16s_C3R, ippiMax_16s_C3R>(op);
        case CV_16SC4: return getMinMaxRow<Ipp16s, 4, ippiMin_16s_C4R, ippiMax_16s_C4R>(op);
        case CV_32SC1: return op == cv::REDUCE_MIN ? ippsReduceRow<Ipp32s, ippsMin_32s> : ippsReduceRow<Ipp32s, ippsMax_32s>;
        case CV_32FC1: // The result for rows with NaN can differ from OpenCV.
            return enforceIPP ? getMinMaxRow<Ipp32f, 1, ippiMin_32f_C1R, ippiMax_32f_C1R>(op) : nullptr;
        default: return nullptr;
        }
    }

    const bool sumToInt = ddepth == CV_32S && depth == CV_8U;
    const bool sumToFloat = ddepth == CV_32F && depth != CV_32S && depth != CV_64F;
    if (ddepth != CV_64F && !sumToFloat && !sumToInt)
        return nullptr;

    if (op == cv::REDUCE_SUM)
    {
        // Very wide rows: the sum may not fit in 32S. C4 is limited to the same width.
        if (depth == CV_8U && width > INT_MAX / 255 && (ddepth == CV_32S || cn == 4))
            return nullptr;
        if (!enforceIPP) // The CPU sum kernels are faster for these cases.
        {
            if (depth == CV_8U && cn != 3 && ddepth != CV_64F)
                return nullptr;
            if ((src_type == CV_16UC1 || src_type == CV_16SC1) && ddepth == CV_32F && width < 512)
                return nullptr;
            if (src_type == CV_32FC1 && (ddepth == CV_32F || width < 640))
                return nullptr;
            if (src_type == CV_64FC1 && width < 1920)
                return nullptr;
        }
        switch (src_type)
        {
        case CV_8UC1:  return sumRow<Ipp8u,  1, ippiSum_8u_C1R>;
        case CV_8UC3:  return sumRow<Ipp8u,  3, ippiSum_8u_C3R>;
        case CV_8UC4:  return sumRow<Ipp8u,  4, ippiSum_8u_C4R>;
        case CV_16UC1: return sumRow<Ipp16u, 1, ippiSum_16u_C1R>;
        case CV_16UC3: return sumRow<Ipp16u, 3, ippiSum_16u_C3R>;
        case CV_16UC4: return sumRow<Ipp16u, 4, ippiSum_16u_C4R>;
        case CV_16SC1: return sumRow16s<1, ippiSum_16s_C1R>;
        case CV_16SC3: return sumRow16s<3, ippiSum_16s_C3R>;
        case CV_16SC4: return sumRow16s<4, ippiSum_16s_C4R>;
        case CV_32FC1: return sumRow<Ipp32f, 1, ippiSum_32f_C1R>;
        case CV_32FC3: return sumRow<Ipp32f, 3, ippiSum_32f_C3R>;
        case CV_32FC4: return sumRow<Ipp32f, 4, ippiSum_32f_C4R>;
        case CV_64FC1: return ippsReduceRow<Ipp64f, ippsSum_64f>;
        default: return nullptr;
        }
    }
    if (op == cv::REDUCE_SUM2)
    {
        if (!enforceIPP && src_type == CV_16SC1 && width < 32) // Two IPP calls per row.
            return nullptr;
        switch (src_type)
        {
        case CV_8UC1:  return sumSqrRow<Ipp8u,  1, ippiDotProd_8u64f_C1R>;
        case CV_8UC3:  return sumSqrRow<Ipp8u,  3, ippiDotProd_8u64f_C3R>;
        case CV_8UC4:  return sumSqrRow<Ipp8u,  4, ippiDotProd_8u64f_C4R>;
        case CV_16UC1: return sumSqrRow<Ipp16u, 1, ippiDotProd_16u64f_C1R>;
        case CV_16UC3: return sumSqrRow<Ipp16u, 3, ippiDotProd_16u64f_C3R>;
        case CV_16UC4: return sumSqrRow<Ipp16u, 4, ippiDotProd_16u64f_C4R>;
        case CV_16SC1: return sumSqrRow16s; // IPP ICV has no C3 and C4 versions.
        case CV_32SC1: return sumSqrRow<Ipp32s, 1, ippiDotProd_32s64f_C1R>;
        case CV_32SC3: return sumSqrRow<Ipp32s, 3, ippiDotProd_32s64f_C3R>;
        case CV_32SC4: return sumSqrRow<Ipp32s, 4, ippiDotProd_32s64f_C4R>;
        case CV_32FC1: return sumSqrRow<Ipp32f, 1, ippiDotProd_32f64f_C1R>;
        case CV_32FC3: return sumSqrRow<Ipp32f, 3, ippiDotProd_32f64f_C3R>;
        case CV_32FC4: return sumSqrRow<Ipp32f, 4, ippiDotProd_32f64f_C4R>;
        case CV_64FC1: return sumSqrRow64f;
        default: return nullptr;
        }
    }
    return nullptr;
}

using AccumulateFunc = IppStatus (*)(const void* src, void* acc, int len);

template<typename T, auto fn>
static IppStatus accumulateRow(const void* src, void* acc, int len)
{
    const IppiSize roi = { len, 1 };
    return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, len * (int)sizeof(T), (Ipp32f*)acc, len * (int)sizeof(Ipp32f), roi);
}

template<typename T, auto fn>
static IppStatus minMaxEvery(const void* src, void* acc, int len)
{
    if constexpr (std::is_same_v<T, Ipp8u>) // MIN/MAX of integers is symmetric: use the in-place form.
        return CV_INSTRUMENT_FUN_IPP(fn, (const T*)src, (const T*)acc, (T*)acc, (Ipp32u)len);
    else
        return CV_INSTRUMENT_FUN_IPP(fn, (const T*)acc, (const T*)src, (T*)acc, (Ipp32u)len);
}

static AccumulateFunc getAccumulateFunc(int op, int depth, int ddepth, int height)
{
    if (op == cv::REDUCE_SUM || op == cv::REDUCE_SUM2)
    {
        if (ddepth != CV_32F)
            return nullptr;
        const bool sum = op == cv::REDUCE_SUM;
        switch (depth)
        {
        case CV_8U:
            // Beyond 2^24, rounding after each row can change the final sum.
            if (height > (1 << 24) / (sum ? 255 : 255 * 255))
            {
                return nullptr;
            }
            return sum ? accumulateRow<Ipp8u, ippiAdd_8u32f_C1IR> : accumulateRow<Ipp8u, ippiAddSquare_8u32f_C1IR>;
        case CV_16U: return sum ? accumulateRow<Ipp16u, ippiAdd_16u32f_C1IR> : accumulateRow<Ipp16u, ippiAddSquare_16u32f_C1IR>;
        case CV_32F: return sum ? accumulateRow<Ipp32f, ippiAdd_32f_C1IR> : accumulateRow<Ipp32f, ippiAddSquare_32f_C1IR>;
        default: return nullptr;
        }
    }
    if ((op == cv::REDUCE_MAX || op == cv::REDUCE_MIN) && ddepth == depth)
    {
        const bool isMax = op == cv::REDUCE_MAX;
        switch (depth)
        {
        case CV_8U:  return isMax ? minMaxEvery<Ipp8u, ippsMaxEvery_8u> : minMaxEvery<Ipp8u, ippsMinEvery_8u>;
        case CV_16U: return isMax ? minMaxEvery<Ipp16u, ippsMaxEvery_16u> : minMaxEvery<Ipp16u, ippsMinEvery_16u>;
        case CV_32F: return isMax ? minMaxEvery<Ipp32f, ippsMaxEvery_32f> : minMaxEvery<Ipp32f, ippsMinEvery_32f>;
        case CV_64F: return isMax ? minMaxEvery<Ipp64f, ippsMaxEvery_64f> : minMaxEvery<Ipp64f, ippsMinEvery_64f>;
        default: return nullptr;
        }
    }
    return nullptr;
}

int ipp_hal_reduce(const uchar* src_data, size_t src_step, int src_type, int width, int height,
                   uchar* dst_data, size_t dst_step, int dst_type, int dim, int op)
{
    CV_HAL_CHECK_USE_IPP();

    const int cn = CV_MAT_CN(src_type);
    const int depth = CV_MAT_DEPTH(src_type), ddepth = CV_MAT_DEPTH(dst_type);
    if (width <= 0 || height <= 0 || cn > 4 || cn != CV_MAT_CN(dst_type))
        return CV_HAL_ERROR_NOT_IMPLEMENTED;
    if (depth > CV_64F || ddepth > CV_64F)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    const size_t esz = CV_ELEM_SIZE1(depth), desz = CV_ELEM_SIZE1(ddepth);
    const int64 len = (int64)width * cn;
    const int64 rowBytes = len * (int64)std::max(esz, desz);
    if (rowBytes > INT_MAX) // IPP takes byte steps as int.
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    ReduceRowFunc reduceRow = dim == 1 ? getReduceRowFunc(op, src_type, ddepth, width) : nullptr;
    AccumulateFunc accumulate = dim == 0 && enforceIPP ? getAccumulateFunc(op, depth, ddepth, height) : nullptr;
    if (!reduceRow && !accumulate)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    // Leave overlapping ROIs to the fallback so it can always read the original source.
    const uchar* srcEnd = src_data + (height - 1) * src_step + (size_t)len * esz;
    const uchar* dstEnd = dim == 1 ? dst_data + (height - 1) * dst_step + cn * desz : dst_data + (size_t)len * desz;
    if (dst_data < srcEnd && src_data < dstEnd)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;

    std::atomic_bool ok{true};
    int nstripes;
    if (reduceRow)
    {
        const bool convertSum = (op == cv::REDUCE_SUM || op == cv::REDUCE_SUM2) && ddepth != CV_64F;
        nstripes = (int)std::clamp<int64>(len * height / (64 * 1024), 1, height);
        cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& range)
        {
            for (int y = range.start; y < range.end; ++y)
            {
                uchar* dst = dst_data + y * dst_step;
                Ipp64f sum[4];
                if (reduceRow(src_data + y * src_step, width, convertSum ? (void*)sum : dst) < 0)
                {
                    ok = false;
                    return;
                }
                if (convertSum)
                {
                    for (int c = 0; c < cn; ++c)
                    {
                        if (ddepth == CV_32F)
                            ((float*)dst)[c] = (float)sum[c];
                        else
                            ((int*)dst)[c] = cv::saturate_cast<int>(sum[c]);
                    }
                }
            }
        }, nstripes);
    }
    else
    {
        const bool fromFirstRow = depth == ddepth && op != cv::REDUCE_SUM2;
        // Split by total work, but keep at least a cache line per stripe.
        nstripes = (int)std::clamp<int64>(len * height / (64 * 1024), 1, std::max<int64>(1, rowBytes / 64));
        cv::parallel_for_(cv::Range(0, (int)len), [&](const cv::Range& range)
        {
            const int n = range.size();
            // Private to this stripe: stripes that accumulate in dst share cache lines at their borders.
            cv::AutoBuffer<uchar> buffer(n * desz);
            uchar* acc = buffer.data();
            const uchar* src = src_data + range.start * esz;
            if (fromFirstRow)
                memcpy(acc, src, n * esz);
            else
                memset(acc, 0, n * desz);
            for (int y = fromFirstRow ? 1 : 0; y < height; ++y)
            {
                if (accumulate(src + y * src_step, acc, n) < 0)
                {
                    ok = false;
                    return;
                }
            }
            memcpy(dst_data + range.start * desz, acc, n * desz);
        }, nstripes);
    }
    if (!ok)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;
    CV_IMPL_ADD(nstripes > 1 ? CV_IMPL_IPP | CV_IMPL_MT : CV_IMPL_IPP);
    return CV_HAL_ERROR_OK;
}

#endif // IPP_VERSION_X100 >= 700
