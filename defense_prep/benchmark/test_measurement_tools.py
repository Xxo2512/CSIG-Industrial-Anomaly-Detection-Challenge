import io
import unittest
import zipfile
from measure_b06 import compare_archives

class ComparisonTests(unittest.TestCase):
    def archive(self, values, compressed):
        path=io.BytesIO()
        with zipfile.ZipFile(path,'w',compression=compressed) as z:
            for k,v in values:z.writestr(k,v)
        path.seek(0)
        return path

    def test_container_compression_does_not_change_entry_comparison(self):
        values=[('submission.csv','group_folder,anomaly_score\nx,0.2\n'),('x.png',b'pixel-data')]
        a=self.archive(values,zipfile.ZIP_STORED)
        b=self.archive(list(reversed(values)),zipfile.ZIP_DEFLATED)
        self.assertTrue(compare_archives(a,b)['all_entry_contents_identical'])

    def test_changed_and_missing_output_are_reported(self):
        a=self.archive([('submission.csv','group_folder,anomaly_score\nx,0.2\n'),('x.png',b'old'),('y.png',b'old')],zipfile.ZIP_STORED)
        b=self.archive([('submission.csv','group_folder,anomaly_score\nx,0.3\n'),('x.png',b'new')],zipfile.ZIP_STORED)
        r=compare_archives(a,b)
        self.assertFalse(r['all_entry_contents_identical'])
        self.assertFalse(r['csv_bytes_identical'])
        self.assertEqual(r['different_entries'],2)
        self.assertEqual(r['missing_entries'],['y.png'])

if __name__=='__main__':unittest.main()
