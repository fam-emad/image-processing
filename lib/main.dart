import 'dart:convert';
import 'dart:io';

import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';

/// Set to 1 to hide the phase 2 groups (Milestone 1 submission).
const int maxPhase = 2;

void main() => runApp(MaterialApp(
      title: 'Image Processing Studio',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: const Color(0xFF0B6E75)),
      home: const Studio(),
    ));

class Param {
  const Param(this.key, this.label, this.min, this.max, this.initial, this.step)
      : options = const [];
  const Param.choice(this.key, this.label, this.options)
      : min = 0, max = 0, initial = 0, step = 1;
  final String key, label;
  final double min, max, initial, step;
  final List<String> options; // non empty: shown as a dropdown
  bool get isChoice => options.isNotEmpty;
  bool get isInt => step >= 1;
}

class Op {
  const Op(this.id, this.name, [this.params = const [], this.spectrum = false]);
  final String id, name;
  final List<Param> params;
  final bool spectrum; // show the magnitude spectrum panel
}

class Group {
  const Group(this.name, this.phase, this.ops);
  final String name;
  final int phase;
  final List<Op> ops;
}

const kernel = Param('kernel_size', 'Kernel size', 3, 15, 5, 2);
const interp = Param.choice('interpolation', 'Interpolation', ['bilinear', 'nearest']);
const interpNearest = Param.choice('interpolation', 'Interpolation', ['nearest', 'bilinear']);
const mode = Param.choice('mode', 'Mode', ['luminance', 'channels']);
const filterType = Param.choice('filter_type', 'Filter type', ['gaussian', 'ideal']);

const groups = [
  Group('Point operations', 1, [
    Op('brightness', 'Brightness', [Param('value', 'Value', -100, 100, 30, 1)]),
    Op('contrast', 'Contrast', [Param('factor', 'Factor', 0, 3, 1.4, 0.1)]),
    Op('negative', 'Negative'),
    Op('grayscale', 'Grayscale'),
    Op('gamma', 'Gamma', [Param('gamma', 'Gamma', 0.2, 3, 0.6, 0.1)]),
    Op('threshold', 'Threshold', [Param('threshold', 'Threshold', 0, 255, 127, 1)]),
  ]),
  Group('Filters', 1, [
    Op('mean_blur', 'Mean blur', [kernel]),
    Op('gaussian_blur', 'Gaussian blur', [kernel, Param('sigma', 'Sigma', 0.5, 5, 1.5, 0.1)]),
    Op('sharpen', 'Sharpen', [Param('amount', 'Amount', 0, 3, 1, 0.1)]),
    Op('edges', 'Edge detection'),
  ]),
  Group('More filters', 2, [
    Op('median', 'Median filter', [kernel]),
    Op('emboss', 'Emboss'),
  ]),
  Group('Histogram', 2, [
    Op('equalize', 'Equalization', [mode]),
    Op('stretch', 'Contrast stretching', [
      Param('low_percent', 'Low percent', 0, 20, 1, 1),
      Param('high_percent', 'High percent', 80, 100, 99, 1),
      mode,
    ]),
  ]),
  Group('Frequency domain', 2, [
    Op('lowpass', 'Low-pass filter',
        [Param('cutoff', 'Cutoff', 0.05, 1, 0.2, 0.05), filterType], true),
    Op('highpass', 'High-pass filter',
        [Param('cutoff', 'Cutoff', 0.05, 1, 0.1, 0.05), filterType], true),
    Op('reconstruct', 'FFT then inverse FFT', [], true),
  ]),
  Group('Geometry', 2, [
    Op('rotate', 'Rotate', [
      Param('angle', 'Angle', -180, 180, 30, 5),
      Param.choice('canvas', 'Canvas', ['expand', 'crop']),
      interp,
    ]),
    Op('scale', 'Scale', [
      Param('scale_x', 'Scale X', 0.25, 3, 1.5, 0.25),
      Param('scale_y', 'Scale Y', 0.25, 3, 1.5, 0.25),
      interp,
    ]),
    Op('translate', 'Translate', [
      Param('shift_x', 'Shift X', -200, 200, 40, 4),
      Param('shift_y', 'Shift Y', -200, 200, 20, 4),
      interpNearest,
    ]),
  ]),
];

class Studio extends StatefulWidget {
  const Studio({super.key});
  @override
  State<Studio> createState() => _StudioState();
}

class _StudioState extends State<Studio> {
  final temp = Directory.systemTemp.createTempSync('studio_');
  final history = <String>[]; // image paths, first one is the original
  final applied = <String>[];
  final cache = <String, String>{}; // 'kind|image' -> plot path
  final visible = [for (final g in groups) if (g.phase <= maxPhase) g];
  late Op op = visible.first.ops.first;
  final values = <String, dynamic>{};
  bool busy = false;
  int counter = 0;

  @override
  void initState() {
    super.initState();
    resetParams(op);
  }

  void resetParams(Op next) {
    op = next;
    values
      ..clear()
      ..addEntries(next.params.map(
          (p) => MapEntry(p.key, p.isChoice ? p.options.first : p.initial)));
  }

  void select(Op next) {
    setState(() => resetParams(next));
    if (next.spectrum) guard(analyse);
  }

  /// Release: engine\engine.exe beside the app. Development: python cli.py.
  Future<void> engine(String id, String src, String dst,
      [Map<String, dynamic> params = const {}]) async {
    final sep = Platform.pathSeparator;
    final exe = File('${File(Platform.resolvedExecutable).parent.path}'
        '${sep}engine${sep}engine.exe');
    final args = [id, src, dst, jsonEncode(params)];
    final result = exe.existsSync()
        ? await Process.run(exe.path, args)
        : await Process.run('python', ['engine_src${sep}cli.py', ...args]);
    if (result.exitCode != 0) throw Exception(result.stderr);
  }

  Future<void> guard(Future<void> Function() task) async {
    setState(() => busy = true);
    try {
      await task();
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Could not finish: $error')));
      }
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  String nextPath() => '${temp.path}${Platform.pathSeparator}${counter++}.png';

  /// Builds the histogram (and the spectrum when needed) of the current image.
  Future<void> analyse() async {
    if (history.isEmpty) return;
    final src = history.last;
    for (final kind in ['histogram', if (op.spectrum) 'spectrum']) {
      final key = '$kind|$src';
      if (!cache.containsKey(key)) {
        final out = nextPath();
        await engine(kind, src, out);
        cache[key] = out;
      }
    }
  }

  Future<void> open() async {
    final file = await openFile(acceptedTypeGroups: const [
      XTypeGroup(label: 'Images', extensions: ['png', 'jpg', 'jpeg', 'bmp'])
    ]);
    if (file == null) return;
    await guard(() async {
      final out = nextPath();
      await engine('convert', file.path, out);
      history
        ..clear()
        ..add(out);
      applied.clear();
      await analyse();
    });
  }

  Future<void> apply() => guard(() async {
        final out = nextPath();
        final params = {
          for (final p in op.params)
            p.key: p.isChoice
                ? values[p.key]
                : p.isInt
                    ? (values[p.key] as double).round()
                    : double.parse((values[p.key] as double).toStringAsFixed(2)),
        };
        await engine(op.id, history.last, out, params);
        history.add(out);
        applied.add(op.name);
        await analyse();
      });

  Future<void> undo() => guard(() async {
        history.removeLast();
        applied.removeLast();
        await analyse();
      });

  Future<void> reset() => guard(() async {
        history.removeRange(1, history.length);
        applied.clear();
        await analyse();
      });

  Future<void> save() async {
    final target = await getSaveLocation(
        suggestedName: 'result.png',
        acceptedTypeGroups: const [
          XTypeGroup(label: 'PNG', extensions: ['png']),
          XTypeGroup(label: 'JPEG', extensions: ['jpg']),
          XTypeGroup(label: 'BMP', extensions: ['bmp']),
        ]);
    if (target == null) return;
    var path = target.path;
    if (!RegExp(r'\.(png|jpe?g|bmp)$', caseSensitive: false).hasMatch(path)) {
      path = '$path.png';
    }
    await guard(() => engine('convert', history.last, path));
  }

  Widget picture(String title, String path) => Expanded(
        child: Column(children: [
          Text(title),
          const SizedBox(height: 8),
          Expanded(child: InteractiveViewer(child: Image.file(File(path)))),
        ]),
      );

  Widget plot(String title, String? path) => Expanded(
        child: Column(children: [
          Text(title, style: Theme.of(context).textTheme.labelMedium),
          const SizedBox(height: 4),
          Expanded(
              child: path == null
                  ? const SizedBox()
                  : Image.file(File(path), fit: BoxFit.contain)),
        ]),
      );

  Widget control(Param p) {
    if (p.isChoice) {
      return Row(children: [
        SizedBox(width: 100, child: Text(p.label)),
        DropdownButton<String>(
          value: values[p.key] as String,
          items: [
            for (final o in p.options) DropdownMenuItem(value: o, child: Text(o))
          ],
          onChanged: (v) => setState(() => values[p.key] = v),
        ),
      ]);
    }
    final v = values[p.key] as double;
    return Row(children: [
      SizedBox(width: 100, child: Text(p.label)),
      Expanded(
        child: Slider(
          min: p.min,
          max: p.max,
          divisions: ((p.max - p.min) / p.step).round(),
          value: v,
          onChanged: (x) => setState(() => values[p.key] = x),
        ),
      ),
      SizedBox(width: 48, child: Text(v.toStringAsFixed(p.isInt ? 0 : 2))),
    ]);
  }

  @override
  Widget build(BuildContext context) {
    final ready = history.isNotEmpty && !busy;
    final canUndo = history.length > 1 && !busy;
    final last = history.isEmpty ? null : history.last;
    return Scaffold(
      appBar: AppBar(title: const Text('Image Processing Studio'), actions: [
        TextButton(onPressed: busy ? null : open, child: const Text('Open')),
        TextButton(onPressed: canUndo ? undo : null, child: const Text('Undo')),
        TextButton(onPressed: canUndo ? reset : null, child: const Text('Reset')),
        TextButton(onPressed: ready ? save : null, child: const Text('Save')),
      ]),
      body: Row(children: [
        SizedBox(
          width: 220,
          child: ListView(children: [
            for (final group in visible) ...[
              Padding(
                  padding: const EdgeInsets.fromLTRB(16, 16, 16, 4),
                  child: Text(group.name,
                      style: Theme.of(context).textTheme.labelLarge)),
              for (final item in group.ops)
                ListTile(
                    dense: true,
                    title: Text(item.name),
                    selected: item == op,
                    onTap: () => select(item)),
            ],
          ]),
        ),
        const VerticalDivider(width: 1),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(children: [
              if (busy) const LinearProgressIndicator(),
              Expanded(
                flex: 3,
                child: history.isEmpty
                    ? const Center(child: Text('Open an image to start.'))
                    : Row(children: [
                        picture('Original', history.first),
                        const SizedBox(width: 16),
                        picture('Processed', history.last),
                      ]),
              ),
              if (last != null)
                SizedBox(
                  height: 150,
                  child: Row(children: [
                    plot('Histogram (processed)', cache['histogram|$last']),
                    if (op.spectrum) ...[
                      const SizedBox(width: 16),
                      plot('Magnitude spectrum (processed)', cache['spectrum|$last']),
                    ],
                  ]),
                ),
              for (final p in op.params) control(p),
              Row(children: [
                Expanded(child: Text(applied.join(' → '))),
                FilledButton(
                    onPressed: ready ? apply : null, child: const Text('Apply')),
              ]),
            ]),
          ),
        ),
      ]),
    );
  }
}
