import unittest,tempfile,subprocess,sys
from pathlib import Path
from zabar.marks import bare,parse,TARGET,ur,VOW
from zabar import Zabar,MODES
class ZabarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.z=Zabar(threads=1)
    def test_empty_and_english(self):
        for s in ['','\r\n\t ','English text 76 €','۱۲۳ / 45  \r\n! 🙂','ُّ','  👩‍🔬']:
            self.assertEqual(self.z(s),s)
    def test_already_marked(self):
        src="مُحَمَّد صَاحِب کو کِتاب مِلی۔  کُل رقم ١٠ روپے۔"
        s,marks=parse(src)
        for mode in MODES:
            t,pred=parse(self.z(src,mode))
            self.assertEqual(t,s)
            for i,v in enumerate(marks):
                if v:self.assertEqual(pred[i],v)
    def test_mixed_text(self):
        s="\ufeff📖  علم کی روشنی\r\nاُردو اور  English\t۰۱۲۳ ،۔! العربية\u200cالف\n\nhttps://domain.test/42 مرحبا "
        for mode in MODES:
            out=self.z(s,mode)
            self.assertEqual(bare(out),bare(s))
            self.assertIn('https://domain.test/42',out)
            self.assertIn('اُ',out)
    def test_vowels(self):
        out=self.z('بچے کتاب پڑھ رہے ہیں۔','vowels')
        self.assertTrue(all(c not in TARGET or c in VOW for c in out))
    def test_segmentation(self):
        s1='کیا آج بارش ہوگی؟';s2='ہم اردو زبان میں کتاب پڑھ رہے ہیں۔'
        for sep in [' ', '\t','\r\n\r\n']:
            for mode in MODES:
                self.assertEqual(self.z(s1+sep+s2,mode),self.z(s1,mode)+sep+self.z(s2,mode))
    def test_long_single_sentence(self):
        s='آج کئی شہر بارش کی زد میں ہیں اور لوگ گھروں کو واپس جا رہے ہیں '*72
        for m in MODES:
            a=self.z(s,m,block=len(s));b=self.z(s,m,block=97)
            self.assertEqual(a,b)
            self.assertEqual(bare(a),s)
    def test_validation(self):
        with self.assertRaises(ValueError):self.z('اردو',mode='x')
        with self.assertRaises(ValueError):self.z('اردو',block=0)
        with self.assertRaises(ValueError):self.z('اردو',confidence=1.5)
    def test_file_io(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'source.txt',Path(d)/'dest.txt'
            s='\ufeffپہلی سطر\r\nدوسری سطر۔\nٹیلی فون ۱۲۳ '
            a.write_bytes(s.encode())
            cmd=[sys.executable,'-m','zabar','--input',str(a),'--output',str(b),'--mode','reading']
            subprocess.run(cmd,check=True)
            self.assertEqual(b.read_bytes(),self.z(s,'reading').encode())
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
if __name__=='__main__':unittest.main()
