#!/usr/bin/env python3
"""LanceDB on S3 as the object-storage backend (12-02, replaces S3 Vectors): create the private bucket that holds the LanceDB tables
and verify that it is private BEFORE any data goes in.

  create   general-purpose bucket in us-east-1 (this machine's region): all four Block Public Access settings on, ACLs disabled
           (BucketOwnerEnforced), default encryption SSE-S3, no bucket policy
  verify   reads the settings back, then checks as an ANONYMOUS client that listing the bucket and reading a canary object are
           denied (403 AccessDenied); exits 1 otherwise

  AWS_PROFILE=lance /dev/shm/venv-lance/bin/python simulations/approximate_hits/lance/lance_bucket.py create
"""
import os
import sys
import argparse
import urllib.error
import urllib.request

BUCKET = os.environ.get("LANCE_BUCKET") or sys.exit("set LANCE_BUCKET to the LanceDB bucket name")
REGION = os.environ.get("LANCE_REGION", "us-east-1")
PREFIX = os.environ.get("LANCE_PREFIX", "lancedb")   # tables live under s3://BUCKET/PREFIX/<index>.lance


def session():
    import boto3
    return boto3.Session(profile_name=os.environ.get("AWS_PROFILE", "lance"), region_name=REGION)


def create(s3):
    names = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    if BUCKET not in names:
        s3.create_bucket(Bucket=BUCKET, ObjectOwnership="BucketOwnerEnforced")     # us-east-1: no LocationConstraint
        print(f"created s3://{BUCKET}", flush=True)
    s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_ownership_controls(Bucket=BUCKET, OwnershipControls={"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]})
    s3.put_bucket_encryption(Bucket=BUCKET, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}, "BucketKeyEnabled": True}]})


def anonymous(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status, r.read(300).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(300).decode(errors="replace")


def verify(s3):
    ok = True
    pab = s3.get_public_access_block(Bucket=BUCKET)["PublicAccessBlockConfiguration"]
    print("block public access:", pab)
    ok &= all(pab.values())
    own = s3.get_bucket_ownership_controls(Bucket=BUCKET)["OwnershipControls"]["Rules"]
    print("object ownership:", own)
    ok &= own == [{"ObjectOwnership": "BucketOwnerEnforced"}]
    enc = s3.get_bucket_encryption(Bucket=BUCKET)["ServerSideEncryptionConfiguration"]["Rules"]
    print("default encryption:", enc)
    ok &= enc[0]["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"] in ("AES256", "aws:kms")
    try:
        s3.get_bucket_policy(Bucket=BUCKET)
        print("bucket policy: PRESENT (unexpected)")
        ok = False
    except s3.exceptions.ClientError as e:
        print("bucket policy:", e.response["Error"]["Code"])
        ok &= e.response["Error"]["Code"] == "NoSuchBucketPolicy"
    s3.put_object(Bucket=BUCKET, Key="canary.txt", Body=b"private canary\n")
    base = f"https://{BUCKET}.s3.{REGION}.amazonaws.com"
    for what, url in (("anonymous list", f"{base}/?list-type=2"), ("anonymous get", f"{base}/canary.txt")):
        code, body = anonymous(url)
        denied = code == 403 and "AccessDenied" in body
        print(f"{what}: HTTP {code} {'AccessDenied' if denied else body[:120]}")
        ok &= denied
    s3.delete_object(Bucket=BUCKET, Key="canary.txt")
    print("PRIVATE" if ok else "NOT VERIFIED PRIVATE", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["create", "verify"])
    a = ap.parse_args()
    s3 = session().client("s3")
    if a.phase == "create":
        create(s3)
    sys.exit(0 if verify(s3) else 1)


if __name__ == "__main__":
    main()
