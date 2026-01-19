import pytest
import tempfile
from PIL import Image, ImageDraw
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector.table_detection import TableDetector, TableDetectionError


class TestTableDetector:
    """Test suite for TableDetector class."""

    def test_initialization_success(self):
        """Test successful model initialization."""
        detector = TableDetector()
        assert detector.model is not None
        assert detector.processor is not None

    def test_detect_invoice_success(self):
        """Test successful table detection on invoice."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "invoice_test.png")
            self._create_invoice_image(filename)

            results = detector.detect(filename, confidence_threshold=0.5)
            assert isinstance(results, list)
            # Verify detection structure
            if results:
                assert all(key in results[0] for key in ['label', 'score', 'box'])

    def test_detect_bank_document_success(self):
        """Test successful table detection on bank document."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "bank_test.png")
            self._create_bank_document_image(filename)

            results = detector.detect(filename, confidence_threshold=0.5)
            assert isinstance(results, list)

    def test_detect_file_not_found(self):
        """Test error handling for non-existent file."""
        detector = TableDetector()

        with pytest.raises(FileNotFoundError):
            detector.detect("non_existent_image.png")

    def test_detect_invalid_image(self):
        """Test error handling for invalid/corrupted image."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "invalid.png")
            with open(filename, "wb") as f:
                f.write(b"invalid image data")

            with pytest.raises(TableDetectionError):
                detector.detect(filename)

    def test_detect_empty_image(self):
        """Test detection on image without tables."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "empty.png")
            img = Image.new('RGB', (500, 500), color='white')
            img.save(filename)

            results = detector.detect(filename, confidence_threshold=0.9)
            assert results == []  # Should return empty list

    def test_detect_confidence_threshold(self):
        """Test different confidence thresholds."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "invoice_conf.png")
            self._create_invoice_image(filename)

            # Low threshold should get more/equal detections than high threshold
            low_results = detector.detect(filename, 0.1)
            high_results = detector.detect(filename, 0.95)

            assert len(low_results) >= len(high_results)

    def test_detect_output_format(self):
        """Test output format consistency."""
        detector = TableDetector()

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir, "invoice_format.png")
            self._create_invoice_image(filename)

            results = detector.detect(filename, confidence_threshold=0.5)

            for detection in results:
                # Check required keys
                assert 'label' in detection
                assert 'score' in detection
                assert 'box' in detection

                # Check value types
                assert isinstance(detection['label'], str)
                assert isinstance(detection['score'], float)
                assert isinstance(detection['box'], list)
                assert len(detection['box']) == 4  # xmin, ymin, xmax, ymax

                # Check value ranges
                assert 0 <= detection['score'] <= 1

    def _create_invoice_image(self, filename: str):
        """Create a test invoice image with a table."""
        img = Image.new('RGB', (800, 1000), color='white')
        draw = ImageDraw.Draw(img)

        # Draw a table
        draw.rectangle([50, 200, 750, 700], outline='black', width=3)

        # Add table rows
        for y in range(250, 700, 50):
            draw.line([50, y, 750, y], fill='gray', width=1)

        # Add table columns
        for x in [200, 400, 600]:
            draw.line([x, 200, x, 700], fill='black', width=2)

        # Add text labels
        draw.text((50, 100), "INVOICE #2024-001", fill='black')

        img.save(filename)

    def _create_bank_document_image(self, filename: str):
        """Create a test bank document image with borderless table."""
        img = Image.new('RGB', (850, 1100), color='white')
        draw = ImageDraw.Draw(img)

        # Draw borderless table rows
        for y in range(150, 900, 40):
            draw.line([80, y, 770, y], fill='darkblue', width=1)

        # Draw subtle column separators
        draw.line([300, 150, 300, 900], fill='lightgray', width=1)
        draw.line([550, 150, 550, 900], fill='lightgray', width=1)

        # Add header
        draw.text((50, 100), "BANK STATEMENT", fill='darkblue')

        img.save(filename)


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, "-v"])