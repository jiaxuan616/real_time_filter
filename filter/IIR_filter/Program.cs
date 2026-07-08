using System.Globalization;
using NWaves.Filters;
using NWaves.Filters.Base;
using NWaves.Filters.Butterworth;
using NWaves.Transforms;

Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;

// ============================================================================
// Parameters
// ============================================================================
const int fs = 250;
const double cutoff = 0.3;
const double fmax = 5.0;
const int nfft = 16384;
const int impLen = 4000;           // 16 s @ 250 Hz
const double dcPole = 0.998;

string outDir = AppContext.BaseDirectory;
string csvPath = Path.Combine(outDir, "filter_data.csv");

Console.WriteLine($"fs={fs} Hz  cutoff={cutoff} Hz  fmax={fmax} Hz  nfft={nfft}");
Console.WriteLine($"Output: {csvPath}");

using var writer = new StreamWriter(csvPath);
writer.WriteLine("filter,domain,x,y");

// ============================================================================
// Helpers
// ============================================================================
void WriteFreqDomain(string name, float[] re, float[] im, int nBins)
{
    for (int i = 0; i < nBins; i++)
    {
        double freq = i * (double)fs / nfft;
        if (freq > fmax) break;

        double mag = Math.Sqrt((double)re[i] * re[i] + (double)im[i] * im[i]);
        double magDb = 20.0 * Math.Log10(Math.Max(mag, 1e-15));
        double phase = Math.Atan2(im[i], re[i]) * 180.0 / Math.PI;

        writer.WriteLine($"{name},mag,{freq:F6},{magDb:E8}");
        writer.WriteLine($"{name},phase,{freq:F6},{phase:E8}");
    }
}

(float[] re, float[] im) ComputeFreqResponse(float[] impulseResponse)
{
    float[] padded = new float[nfft];
    Array.Copy(impulseResponse, padded, Math.Min(impulseResponse.Length, nfft));

    int nBins = nfft / 2 + 1;
    float[] re = new float[nBins];
    float[] im = new float[nBins];

    var fft = new RealFft(nfft);
    fft.Direct(padded, re, im);

    return (re, im);
}

float[] ComputeImpulseResponse(IOnlineFilter filter)
{
    float[] ir = new float[impLen];
    for (int i = 0; i < impLen; i++)
    {
        float input = (i == 0) ? 1.0f : 0.0f;
        ir[i] = filter.Process(input);
    }
    return ir;
}

// ============================================================================
// Butterworth High-Pass Filters (orders 1–4)
// ============================================================================
int nBins = nfft / 2 + 1;

for (int order = 1; order <= 4; order++)
{
    string name = $"BW_HP_N{order}";
    Console.WriteLine($"BW HP N={order} ...");

    // Impulse response via NWaves online filtering (= real-time code path)
    var hp = new HighPassFilter(cutoff / fs, order);
    float[] ir = ComputeImpulseResponse(hp);

    // Frequency response: FFT of impulse response
    var (re, im) = ComputeFreqResponse(ir);
    WriteFreqDomain(name, re, im, nBins);
}

// ============================================================================
// Bessel High-Pass Filters (orders 1–3)
// ============================================================================
for (int order = 1; order <= 3; order++)
{
    string name = $"BE_HP_N{order}";
    Console.WriteLine($"Bessel HP N={order} ...");

    var hp = new NWaves.Filters.Bessel.HighPassFilter(cutoff / fs, order);
    float[] ir = ComputeImpulseResponse(hp);

    var (re, im) = ComputeFreqResponse(ir);
    WriteFreqDomain(name, re, im, nBins);
}

// ============================================================================
// DC Removal Filter
// ============================================================================
{
    Console.WriteLine($"DC Removal (pole={dcPole}) ...");

    var dc = new DcRemovalFilter(dcPole);
    float[] ir = ComputeImpulseResponse(dc);

    var (re, im) = ComputeFreqResponse(ir);
    WriteFreqDomain("DC_Removal", re, im, nBins);
}

Console.WriteLine("Done.");
