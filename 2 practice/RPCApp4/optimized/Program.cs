using System.Diagnostics;

namespace RPCApp4.Optimized;

public static class SortAlgorithms
{
    // Same in-place ascending ordering for int[], using introspective sort.
    public static void Sort(int[] array)
    {
        // Also preserves the original NullReferenceException for a null input.
        if (array.Length < 2) return;
        Array.Sort(array);
    }
}

internal static class Program
{
    private static void Main()
    {
        int[] array = { 64, 34, 25, 12, 22, 11, 90 };
        var stopwatch = Stopwatch.StartNew();
        SortAlgorithms.Sort(array);
        stopwatch.Stop();
        Console.WriteLine("Отсортированный массив: " + string.Join(", ", array));
        Console.WriteLine("Время: " + stopwatch.ElapsedTicks + " тиков");
    }
}
