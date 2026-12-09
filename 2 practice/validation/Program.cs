using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using RPCApp4.Optimized;

internal static class Program
{
    private const int Seed = 1729;
    private const int Repeats = 7;
    // Test and benchmark the unchanged method from the original project.
    private static readonly Action<int[]> Baseline = Assembly.Load("RPCApp4")
        .GetType("Program", throwOnError: true)!
        .GetMethod("BubbleSort", BindingFlags.NonPublic | BindingFlags.Static)!
        .CreateDelegate<Action<int[]>>();
    private static readonly Action<int[]> Optimized = SortAlgorithms.Sort;

    private static void Main(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--output") i++;
            else if (args[i] is not ("--test" or "--benchmark"))
                throw new ArgumentException($"Unknown argument: {args[i]}");
        }
        int outputIndex = Array.IndexOf(args, "--output");
        if (outputIndex >= 0 && outputIndex + 1 == args.Length)
            throw new ArgumentException("--output requires a directory.");
        string output = outputIndex >= 0 ? args[outputIndex + 1] : Directory.GetCurrentDirectory();
        Directory.CreateDirectory(output);
        int testCount = RunTests();
        var testResult = new { passed = testCount, failed = 0, seed = Seed,
            checks = new[] { "Exact baseline equivalence", "Ascending order", "Frequency preservation", "Idempotence" } };
        WriteJson(Path.Combine(output, "test_results.json"), testResult);
        Console.WriteLine($"PASS: {testCount} correctness cases");
        if (!args.Contains("--benchmark")) return;

        // Warm both algorithms before any calibration or measurement.
        var warmup = MakeData(1024, "random", new Random(Seed));
        for (int i = 0; i < 32; i++)
        {
            Baseline((int[])warmup.Clone());
            Optimized((int[])warmup.Clone());
        }
        var rows = new List<BenchmarkRow>();
        foreach (string distribution in new[] { "random", "sorted", "reversed" })
        foreach (int n in new[] { 100, 1000, 5000, 10000, 20000 })
        {
            var input = MakeData(n, distribution, new Random(Seed + n));
            var expected = (int[])input.Clone();
            Baseline(expected);
            CheckInvariants(input, expected);
            int baselineBatch = Calibrate(Baseline, input);
            int optimizedBatch = Calibrate(Optimized, input);
            var before = new double[Repeats];
            var after = new double[Repeats];
            for (int sample = 0; sample < Repeats; sample++)
            {
                // Alternate order to reduce systematic first/second bias.
                if (sample % 2 == 0)
                {
                    before[sample] = Measure(Baseline, input, expected, baselineBatch);
                    after[sample] = Measure(Optimized, input, expected, optimizedBatch);
                }
                else
                {
                    after[sample] = Measure(Optimized, input, expected, optimizedBatch);
                    before[sample] = Measure(Baseline, input, expected, baselineBatch);
                }
            }
            var row = new BenchmarkRow(n, distribution, (long)n * (n - 1) / 2,
                n * Math.Log2(n), baselineBatch, optimizedBatch, before, after);
            rows.Add(row);
            Console.WriteLine(FormattableString.Invariant(
                $"{distribution,-8} n={n,5}: {row.BaselineMedianMs:F6} -> {row.OptimizedMedianMs:F6} ms; {row.Speedup:F2}x"));
        }
        WriteJson(Path.Combine(output, "benchmark_results.json"), new
        {
            environment = new { runtime = RuntimeInformation.FrameworkDescription,
                os = RuntimeInformation.OSDescription, architecture = RuntimeInformation.ProcessArchitecture.ToString(),
                processor = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),
                logical_processors = Environment.ProcessorCount, stopwatch_frequency = Stopwatch.Frequency,
                configuration = "Release", tiered_compilation = false, seed = Seed, repeats = Repeats,
                generated_at_utc = DateTimeOffset.UtcNow },
            testResult, rows
        });
        var csv = new StringBuilder("distribution,n,comparisons,n_log2_n,baseline_ms,optimized_ms,speedup,baseline_ms_per_n2,optimized_ms_per_nlogn\n");
        foreach (var row in rows)
            csv.AppendLine(FormattableString.Invariant($"{row.Distribution},{row.N},{row.BaselineComparisons},{row.NLog2N:R},{row.BaselineMedianMs:R},{row.OptimizedMedianMs:R},{row.Speedup:R},{row.BaselineMedianMs / ((double)row.N * row.N):R},{row.OptimizedMedianMs / row.NLog2N:R}"));
        File.WriteAllText(Path.Combine(output, "benchmark_results.csv"), csv.ToString());
    }

    private static int RunTests()
    {
        int count = 0;
        int[][] examples = { Array.Empty<int>(), new[] { 1 }, new[] { 2, 1 },
            new[] { 1, 2 }, new[] { 7, 7, 7 }, new[] { 64, 34, 25, 12, 22, 11, 90 },
            new[] { int.MaxValue, 0, int.MinValue, -1, 1, int.MinValue },
            Enumerable.Range(-128, 256).ToArray(), Enumerable.Range(-128, 256).Reverse().ToArray(),
            new[] { -5, -1, -3, -1, 0, 5 } };
        foreach (var input in examples) { CheckCase(input); count++; }
        // Exhaust all arrays of lengths 0..7 over {-1, 0, 1}.
        for (int length = 0; length <= 7; length++)
        for (int code = 0; code < (int)Math.Pow(3, length); code++)
        {
            var input = new int[length];
            int digits = code;
            for (int i = 0; i < length; i++) { input[i] = digits % 3 - 1; digits /= 3; }
            CheckCase(input); count++;
        }
        var random = new Random(Seed);
        for (int trial = 0; trial < 1000; trial++)
        {
            var input = new int[random.Next(257)];
            for (int i = 0; i < input.Length; i++)
                input[i] = trial % 2 == 0 ? random.Next(-8, 9) : (int)random.NextInt64(int.MinValue, (long)int.MaxValue + 1);
            CheckCase(input); count++;
        }
        foreach (var sort in new[] { Baseline, Optimized })
        {
            try { sort(null!); throw new InvalidOperationException("Null input did not throw."); }
            catch (NullReferenceException) { }
        }
        count++;
        return count;
    }

    private static void CheckCase(int[] input)
    {
        var before = (int[])input.Clone();
        var after = (int[])input.Clone();
        Baseline(before); Optimized(after);
        if (!before.SequenceEqual(after)) throw new InvalidOperationException("Baseline mismatch.");
        CheckInvariants(input, after);
        var again = (int[])after.Clone();
        Optimized(again);
        if (!again.SequenceEqual(after)) throw new InvalidOperationException("Idempotence failed.");
    }

    private static void CheckInvariants(int[] input, int[] result)
    {
        if (input.Length != result.Length) throw new InvalidOperationException("Length mismatch.");
        for (int i = 1; i < result.Length; i++)
            if (result[i - 1] > result[i]) throw new InvalidOperationException("Order mismatch.");
        var counts = new Dictionary<int, int>();
        foreach (int value in input) counts[value] = counts.GetValueOrDefault(value) + 1;
        foreach (int value in result)
        {
            if (!counts.TryGetValue(value, out int count) || count == 0)
                throw new InvalidOperationException("Frequency mismatch.");
            counts[value] = count - 1;
        }
        if (counts.Values.Any(c => c != 0)) throw new InvalidOperationException("Lost values.");
    }

    private static int[] MakeData(int n, string distribution, Random random) => distribution switch
    {
        "random" => Enumerable.Range(0, n).Select(_ => random.Next(-1000000, 1000001)).ToArray(),
        "sorted" => Enumerable.Range(0, n).ToArray(),
        "reversed" => Enumerable.Range(0, n).Reverse().ToArray(),
        _ => throw new ArgumentException("Unknown distribution.")
    };

    private static int Calibrate(Action<int[]> sort, int[] input)
    {
        var copy = (int[])input.Clone();
        long start = Stopwatch.GetTimestamp();
        sort(copy);
        double milliseconds = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        int memoryLimit = Math.Max(1, 8_000_000 / input.Length);
        return (int)Math.Clamp(10.0 / Math.Max(milliseconds, 0.000001), 1, Math.Min(8192, memoryLimit));
    }

    private static double Measure(Action<int[]> sort, int[] input, int[] expected, int batch)
    {
        // Allocate and clone before starting the timer. Sort fresh data each time.
        var copies = new int[batch][];
        for (int i = 0; i < batch; i++) copies[i] = (int[])input.Clone();
        long start = Stopwatch.GetTimestamp();
        foreach (var copy in copies) sort(copy);
        double milliseconds = Stopwatch.GetElapsedTime(start).TotalMilliseconds / batch;
        foreach (var copy in copies)
            if (!copy.SequenceEqual(expected)) throw new InvalidOperationException("Benchmark result mismatch.");
        return milliseconds;
    }

    private static void WriteJson(string path, object value) => File.WriteAllText(path,
        JsonSerializer.Serialize(value, new JsonSerializerOptions { WriteIndented = true }));

    private sealed record BenchmarkRow(int N, string Distribution, long BaselineComparisons, double NLog2N,
        int BaselineBatch, int OptimizedBatch, double[] BaselineSamplesMs, double[] OptimizedSamplesMs)
    {
        public double BaselineMedianMs => Median(BaselineSamplesMs);
        public double OptimizedMedianMs => Median(OptimizedSamplesMs);
        public double Speedup => BaselineMedianMs / OptimizedMedianMs;
        private static double Median(double[] values) => values.OrderBy(x => x).ElementAt(values.Length / 2);
    }
}
