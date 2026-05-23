import 'dart:io';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

void main() {
  runApp(const RuralDermaApp());
}

class RuralDermaApp extends StatelessWidget {
  const RuralDermaApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Rural Derma AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF2E7D32),
        ),
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  Interpreter? _interpreter;
  List<String> _labels           = [];
  Map<String, dynamic> _metadata = {};
  File? _selectedImage;
  bool _isLoading                = false;
  bool _modelLoaded              = false;
  String _loadingStatus          = 'Initializing...';
  Map<String, dynamic>? _result;

  final Map<String, Color> _riskColors = {
    'CRITICAL':     const Color(0xFFB71C1C),
    'HIGH':         const Color(0xFFE65100),
    'MODERATE':     const Color(0xFFF9A825),
    'LOW/MODERATE': const Color(0xFF558B2F),
    'SAFE':         const Color(0xFF1B5E20),
  };

  final Map<String, IconData> _riskIcons = {
    'CRITICAL':     Icons.emergency,
    'HIGH':         Icons.warning,
    'MODERATE':     Icons.info,
    'LOW/MODERATE': Icons.check_circle_outline,
    'SAFE':         Icons.check_circle,
  };

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      setState(() {
        _isLoading     = true;
        _loadingStatus = 'Loading AI model...';
      });

      // ── Copy tflite from assets to temp file ──────────
      final byteData = await rootBundle.load('assets/rural_derma.tflite');
      final buffer   = byteData.buffer;

      final tempDir  = await getTemporaryDirectory();
      final tempFile = File('${tempDir.path}/rural_derma.tflite');
      await tempFile.writeAsBytes(
        buffer.asUint8List(byteData.offsetInBytes, byteData.lengthInBytes)
      );

      // ── Load from temp file ───────────────────────────
      _interpreter = await Interpreter.fromFile(
        tempFile,
        options: InterpreterOptions()..threads = 2,
      );

      setState(() => _loadingStatus = 'Loading labels...');
      final labelsData = await rootBundle.loadString('assets/labels.txt');
      _labels = labelsData.trim().split('\n');

      setState(() => _loadingStatus = 'Loading metadata...');
      final metaData = await rootBundle.loadString('assets/metadata.json');
      _metadata = json.decode(metaData);

      setState(() {
        _modelLoaded   = true;
        _isLoading     = false;
        _loadingStatus = 'Model Ready';
      });

      debugPrint('✅ Model loaded! Classes: $_labels');

    } catch (e) {
      setState(() {
        _isLoading     = false;
        _modelLoaded   = false;
        _loadingStatus = 'Error: ${e.toString()}';
      });
      debugPrint('❌ Error: $e');
      if (mounted) {
        showDialog(
          context: context,
          builder: (ctx) => AlertDialog(
            title: const Text('⚠️ Model Load Error'),
            content: SingleChildScrollView(child: Text(e.toString())),
            actions: [
              TextButton(
                onPressed: () { Navigator.pop(ctx); _loadModel(); },
                child: const Text('Retry'),
              ),
            ],
          ),
        );
      }
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    final picker = ImagePicker();
    final picked = await picker.pickImage(
      source:       source,
      maxWidth:     800,
      maxHeight:    800,
      imageQuality: 90,
    );

    if (picked != null) {
      setState(() {
        _selectedImage = File(picked.path);
        _result        = null;
      });
      await _runInference();
    }
  }

  Future<void> _runInference() async {
    if (_interpreter == null || _selectedImage == null) return;

    setState(() {
      _isLoading     = true;
      _loadingStatus = 'Analyzing image...';
    });

    try {
      final imageBytes = await _selectedImage!.readAsBytes();
      img.Image? image = img.decodeImage(imageBytes);
      if (image == null) return;

      img.Image resized = img.copyResize(image, width: 224, height: 224);

      var input = List.generate(
        1, (_) => List.generate(
          224, (y) => List.generate(
            224, (x) {
              final pixel = resized.getPixel(x, y);
              return [
                pixel.r / 255.0,
                pixel.g / 255.0,
                pixel.b / 255.0,
              ];
            },
          ),
        ),
      );

      var output = List.generate(
        1, (_) => List.filled(_labels.length, 0.0)
      );

      _interpreter!.run(input, output);

      List<double> scores  = List<double>.from(output[0]);
      int predIndex        = scores.indexOf(
        scores.reduce((a, b) => a > b ? a : b)
      );
      String predClass  = _labels[predIndex].trim();
      double confidence = scores[predIndex] * 100;

      String riskLevel = _metadata['risk_levels'][predClass] ?? 'UNKNOWN';
      String action    = _metadata['actions'][predClass] ?? 'Consult a doctor';

      Map<String, double> allScores = {};
      for (int i = 0; i < _labels.length; i++) {
        allScores[_labels[i].trim()] = scores[i] * 100;
      }

      var sortedScores = Map.fromEntries(
        allScores.entries.toList()
          ..sort((a, b) => b.value.compareTo(a.value))
      );

      setState(() {
        _result = {
          'class':      predClass,
          'confidence': confidence,
          'risk':       riskLevel,
          'action':     action,
          'scores':     sortedScores,
        };
        _isLoading     = false;
        _loadingStatus = 'Model Ready';
      });

    } catch (e) {
      setState(() {
        _isLoading     = false;
        _loadingStatus = 'Model Ready';
      });
      debugPrint('❌ Inference error: $e');
      if (mounted) {
        showDialog(
          context: context,
          builder: (ctx) => AlertDialog(
            title: const Text('⚠️ Analysis Error'),
            content: Text(e.toString()),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx),
                child: const Text('OK'),
              ),
            ],
          ),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFF5F5F5),
      appBar: AppBar(
        backgroundColor: const Color(0xFF2E7D32),
        title: const Row(
          children: [
            Icon(Icons.medical_services, color: Colors.white),
            SizedBox(width: 8),
            Text(
              'Rural Derma AI',
              style: TextStyle(
                color:      Colors.white,
                fontWeight: FontWeight.bold,
              ),
            ),
          ],
        ),
        actions: [
          Container(
            margin:  const EdgeInsets.all(8),
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
            decoration: BoxDecoration(
              color: _modelLoaded
                  ? Colors.green[200]
                  : (_loadingStatus.contains('Error')
                      ? Colors.red[200]
                      : Colors.orange[200]),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Text(
              _modelLoaded ? '● Model Ready' : '● $_loadingStatus',
              style: const TextStyle(fontSize: 11),
            ),
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [

            // ── Header ───────────────────────────────────
            Card(
              color: const Color(0xFF2E7D32),
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: [
                    const Icon(Icons.health_and_safety,
                        size: 48, color: Colors.white),
                    const SizedBox(height: 8),
                    const Text(
                      'Skin Condition Analyzer',
                      style: TextStyle(
                        color:      Colors.white,
                        fontSize:   20,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Works 100% Offline • No Internet Required',
                      style: TextStyle(
                        color:    Colors.green[100],
                        fontSize: 13,
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            // ── Loading status bar ────────────────────────
            if (!_modelLoaded)
              Card(
                color: Colors.orange[50],
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Row(
                    children: [
                      const SizedBox(
                        width:  20,
                        height: 20,
                        child:  CircularProgressIndicator(strokeWidth: 2),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          _loadingStatus,
                          style: const TextStyle(fontWeight: FontWeight.w500),
                        ),
                      ),
                      TextButton(
                        onPressed: _loadModel,
                        child: const Text('Retry'),
                      ),
                    ],
                  ),
                ),
              ),

            if (!_modelLoaded) const SizedBox(height: 16),

            // ── Image display ─────────────────────────────
            Card(
              child: Container(
                height: 250,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(12),
                  color:        Colors.grey[200],
                ),
                child: _selectedImage != null
                    ? ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: Image.file(
                          _selectedImage!,
                          fit: BoxFit.cover,
                        ),
                      )
                    : Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(Icons.add_photo_alternate,
                              size: 64, color: Colors.grey[400]),
                          const SizedBox(height: 8),
                          Text(
                            'Take or select a photo',
                            style: TextStyle(color: Colors.grey[500]),
                          ),
                        ],
                      ),
              ),
            ),
            const SizedBox(height: 16),

            // ── Buttons ───────────────────────────────────
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _modelLoaded
                        ? () => _pickImage(ImageSource.camera)
                        : null,
                    icon:  const Icon(Icons.camera_alt),
                    label: const Text('Camera'),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF2E7D32),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 14),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _modelLoaded
                        ? () => _pickImage(ImageSource.gallery)
                        : null,
                    icon:  const Icon(Icons.photo_library),
                    label: const Text('Gallery'),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF1565C0),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 14),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 16),

            // ── Analyzing indicator ───────────────────────
            if (_isLoading && _modelLoaded)
              const Card(
                child: Padding(
                  padding: EdgeInsets.all(24),
                  child: Column(
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 12),
                      Text('Analyzing skin condition...'),
                    ],
                  ),
                ),
              ),

            // ── Results ───────────────────────────────────
            if (_result != null) ...[

              Card(
                color: _riskColors[_result!['risk']] ?? Colors.grey,
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    children: [
                      Icon(
                        _riskIcons[_result!['risk']] ?? Icons.help,
                        size:  48,
                        color: Colors.white,
                      ),
                      const SizedBox(height: 8),
                      Text(
                        _result!['class'],
                        style: const TextStyle(
                          color:      Colors.white,
                          fontSize:   24,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        'Confidence: ${(_result!['confidence'] as double).toStringAsFixed(1)}%',
                        style: TextStyle(
                          color:    Colors.white.withOpacity(0.9),
                          fontSize: 16,
                        ),
                      ),
                      const SizedBox(height: 8),
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 12, vertical: 6),
                        decoration: BoxDecoration(
                          color: Colors.white.withOpacity(0.2),
                          borderRadius: BorderRadius.circular(20),
                        ),
                        child: Text(
                          '⚠️ Risk: ${_result!['risk']}',
                          style: const TextStyle(
                            color:      Colors.white,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),

              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Row(
                        children: [
                          Icon(Icons.medical_information,
                              color: Color(0xFF2E7D32)),
                          SizedBox(width: 8),
                          Text(
                            'Recommended Action',
                            style: TextStyle(
                              fontWeight: FontWeight.bold,
                              fontSize:   16,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      Text(
                        _result!['action'],
                        style: const TextStyle(fontSize: 15),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),

              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'All Class Scores',
                        style: TextStyle(
                          fontWeight: FontWeight.bold,
                          fontSize:   16,
                        ),
                      ),
                      const SizedBox(height: 12),
                      ...(_result!['scores'] as Map<String, double>)
                          .entries
                          .map((entry) {
                        return Padding(
                          padding: const EdgeInsets.only(bottom: 8),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                mainAxisAlignment:
                                    MainAxisAlignment.spaceBetween,
                                children: [
                                  Text(entry.key),
                                  Text(
                                    '${entry.value.toStringAsFixed(1)}%',
                                    style: const TextStyle(
                                        fontWeight: FontWeight.bold),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 4),
                              LinearProgressIndicator(
                                value:           entry.value / 100,
                                backgroundColor: Colors.grey[200],
                                color:           const Color(0xFF2E7D32),
                              ),
                            ],
                          ),
                        );
                      }),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),

              Card(
                color: Colors.orange[50],
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Row(
                    children: [
                      Icon(Icons.info_outline, color: Colors.orange[700]),
                      const SizedBox(width: 8),
                      const Expanded(
                        child: Text(
                          'This is an AI-assisted triage tool. '
                          'Always consult a qualified healthcare '
                          'professional for final diagnosis.',
                          style: TextStyle(fontSize: 12),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }
}