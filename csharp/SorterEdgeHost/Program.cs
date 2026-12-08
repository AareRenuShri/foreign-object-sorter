using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SorterEdgeHost;

/// <summary>
/// C# (.NET 8) ONNX Runtime edge inference & ejection timing host.
/// Demonstrates cross-platform deployment of the INT8 quantized detector
/// and latency-compensated solenoid trigger scheduling.
/// </summary>
public static class Program
{
    private static readonly string[] KnownClasses = { "wood_chip", "plastic", "paper", "metal" };

    public static void Main(string[] args)
    {
        string modelPath = args.Length > 0
            ? args[0]
            : Path.GetFullPath(Path.Combine("..", "..", "artifacts", "models", "detector_int8.onnx"));

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"[SorterEdgeHost] Model not found at: {modelPath}");
            Console.WriteLine("Run `python -m src.pipeline.train_detector` first to export detector_int8.onnx.");
            return;
        }

        var opts = new SessionOptions
        {
            IntraOpNumThreads = 2,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        };

        using var session = new InferenceSession(modelPath, opts);
        string inputName = session.InputMetadata.Keys.First();

        // Warmup + benchmark 100 frames of 1x3x192x192 RGB input
        var inputTensor = new DenseTensor<float>(new[] { 1, 3, 192, 192 });
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) };

        for (int i = 0; i < 5; i++)
        {
            using var _ = session.Run(inputs);
        }

        var sw = Stopwatch.StartNew();
        const int iterations = 100;
        for (int i = 0; i < iterations; i++)
        {
            using var results = session.Run(inputs);
        }
        sw.Stop();

        double meanMs = sw.Elapsed.TotalMilliseconds / iterations;
        double fps = 1000.0 / meanMs;

        // Example timing calculation matching Python controller
        double nozzleXM = 0.56;
        double detectedXM = 0.28;
        double beltSpeedMps = 0.45;
        double valveDelayS = 0.018;
        double halfPulseS = 0.0175;
        double pipelineLatencyS = meanMs / 1000.0;

        double tTravel = (nozzleXM - detectedXM) / beltSpeedMps;
        double tFireDelayMs = (tTravel - valveDelayS - halfPulseS - pipelineLatencyS) * 1000.0;

        Console.WriteLine("=== SorterEdgeHost (.NET 8 / ONNX Runtime) ===");
        Console.WriteLine($"Model:            {Path.GetFileName(modelPath)}");
        Console.WriteLine($"Classes:          {string.Join(", ", KnownClasses)}");
        Console.WriteLine($"Mean Latency:     {meanMs:F2} ms ({fps:F1} FPS)");
        Console.WriteLine($"Sample Schedule:  x={detectedXM:F2}m -> nozzle={nozzleXM:F2}m @ {beltSpeedMps:F2}m/s => FIRE in {tFireDelayMs:F1} ms");
    }
}
